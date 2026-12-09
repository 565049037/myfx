// SPDX-FileCopyrightText: 2026 HUANG Qiu-yu
// SPDX-License-Identifier: GPL-3.0-or-later

#include <stdio.h>
#include <string.h>
#include <time.h>
#include <malloc.h>
#include <vdifio.h>
#include <stdbool.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <dirent.h>
#include <cuda_runtime.h>
#include <vector>
#include <cmath>
#include <cufft.h>
#include <iostream>
#include <fcntl.h>
#include <unistd.h>
#include <sstream>
#include <algorithm>
#include <future>
#include <chrono>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <stdexcept>
#include <cerrno>
#include "input_config.hpp"
#define PI 3.1415926535
#define EPS 1e-15

double now_sec(){
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::string str_buf;
//计算配置
struct setting {
    int nfft;//FFT点数
    double start_time;//s 开始时间
    double calc_duration;//s 积分时间
    double duration;//总计算时长
    bool has_ref_time=false;
    int ref_mjd=0;
    double ref_second=0.0;
    int channel_num;//要计算的通道个数
    std::vector<int> a0_channel;//要计算的通道
    std::vector<int> a1_channel;
    double fft_duration;
    double maxmen_duration;
    bool addwindow;//是否加窗
    bool quant_corr=false;//是否进行量化补偿
}cfg;
struct QuantCorrParams{
    // Eq.(14): cross Y = gain * X. Eq.(9): auto Y = gain * X + offset.
    // myfx matrices are flattened channel-major: index = ch*nfft + freq.
    std::string dir;
    std::vector<double> xc_gain;
    std::vector<double> ac0_gain;
    std::vector<double> ac1_gain;
    std::vector<double> ac0_offset;
    std::vector<double> ac1_offset;
    bool loaded=false;
}quant_corr;
//台站配置
struct VDIFAntennParams{
    std::string dirname;//文件夹名
    std::string vdifprefix;//文件名前缀
    std::string vdifsuffix;
    int vdif_start;//起始文件序号
    bool single_file=false;//是否直接指定单个文件名（单文件模式）
    std::string single_file_name;//单文件模式下直接指定的完整文件名
    std::vector<std::string> vdifnamelist;//文件名列表
    int channel_index;//数据所在通道
    std::string antennaname;
    int mjd=0;
    double second=0.0;
    double file_duration=0.0;
    double total_duration=0.0;
    int frame_num=0;
    double x;//台站坐标
    double y;
    double z;
    double d_coeff[6]={0,0,0,0,0,0};//时延模型
    double dr_coeff[6]={0,0,0,0,0,0};
    signed char *data;
};
struct VDIFCommonParams{
    double sampleFreq;//Hz 采样率
    double freq;//Hz 中心频率
    int vdif_num;//要使用的vdif文件数量
    double ra;//源坐标
    double dec;
    double duration;//文件时长
    int frame_num;//总帧数
    int frame_bytes;//一帧字节数
    int frame_data_num;//一帧单通道数据量
    int nbit;//量化分辨率
    int channel_num;//总通道数
    bool isComplex;//是否复数
    int mjd;//vdif文件起始时间
    double second;
    double s_time;//相对有效时间
    double e_time;
    double u_coeff[6]={0,0,0,0,0,0};//uvw模型
    double v_coeff[6]={0,0,0,0,0,0};
    double w_coeff[6]={0,0,0,0,0,0};
};
struct VDIF{
    VDIFAntennParams a0,a1;
    VDIFCommonParams comm;
}obs;
struct SWINParams{
    std::string dir;//swin文件路径
    std::string prefix;//swin文件前缀
    std::string name;//swin文件名
    double duration;//swin文件时长
    FILE *file;
}swout;
// 定义 SWIN 文件头部结构
#pragma pack(push, 1)
struct SWINHeader{
    uint32_t sync_word=0xFF00FF00;
    int32_t header_version=1;
    int32_t baseline_num=258;
    int32_t mjd=0;
    double second=0;
    uint32_t config_index=0;
    uint32_t source_index=0;
    uint32_t freq_index=0;
    char polarisation_pair[2]={'R','R'};
    int32_t pulsar_bin=0;
    double data_weight=1.0f;
    double u=0;
    double v=0;
    double w=0;
}swin_h;
#pragma pack(pop)

static void check_cuda(cudaError_t err,const char *expr,const char *file,int line){
    if(err!=cudaSuccess){
        std::ostringstream oss;
        oss<<"CUDA error at "<<file<<":"<<line<<" in "<<expr<<": "<<cudaGetErrorString(err);
        throw std::runtime_error(oss.str());
    }
}

static void check_cufft(cufftResult err,const char *expr,const char *file,int line){
    if(err!=CUFFT_SUCCESS){
        std::ostringstream oss;
        oss<<"cuFFT error at "<<file<<":"<<line<<" in "<<expr<<": "<<(int)err;
        throw std::runtime_error(oss.str());
    }
}

#define CHECK_CUDA(expr) check_cuda((expr),#expr,__FILE__,__LINE__)
#define CHECK_CUFFT(expr) check_cufft((expr),#expr,__FILE__,__LINE__)

static FILE* checked_fopen(const std::string& path,const char *mode){
    FILE *file=fopen(path.c_str(),mode);
    if(file==NULL){
        std::ostringstream oss;
        oss<<"failed to open "<<path<<": "<<strerror(errno);
        throw std::runtime_error(oss.str());
    }
    return file;
}

static void ensure_dir_exists(const std::string& dir){
    if(dir.empty()) throw std::runtime_error("output directory is empty");
    DIR *d=opendir(dir.c_str());
    if(d!=NULL){
        closedir(d);
        return;
    }
    if(mkdir(dir.c_str(),0755)!=0 && errno!=EEXIST){
        std::ostringstream oss;
        oss<<"failed to create directory "<<dir<<": "<<strerror(errno);
        throw std::runtime_error(oss.str());
    }
    d=opendir(dir.c_str());
    if(d==NULL){
        std::ostringstream oss;
        oss<<"failed to open directory "<<dir<<": "<<strerror(errno);
        throw std::runtime_error(oss.str());
    }
    closedir(d);
}
/////////////////////////////////////////////////////////
std::vector<double> read_csv_matrix_flat(const std::string& filename){
    std::vector<double> data;
    if(filename.empty()) return data;
    std::ifstream fin(filename);
    if(!fin.is_open()){
        std::ostringstream oss;
        oss<<"failed to open quantization correction matrix "<<filename;
        throw std::runtime_error(oss.str());
    }
    std::string line, token;
    while(std::getline(fin,line)){
        std::replace(line.begin(),line.end(),',',' ');
        std::stringstream ss(line);
        while(ss>>token){
            try{
                data.push_back(std::stod(token));
            }catch(const std::exception& e){
                std::ostringstream oss;
                oss<<"invalid number in "<<filename<<": "<<token;
                throw std::runtime_error(oss.str());
            }
        }
    }
    if(data.empty()){
        std::ostringstream oss;
        oss<<"quantization correction matrix is empty: "<<filename;
        throw std::runtime_error(oss.str());
    }
    return data;
}

void load_quant_corr_matrices(){
    if(quant_corr.dir.empty()) throw std::runtime_error("quantization correction enabled but parameter path is empty");
    if(quant_corr.dir.back()!='/' && quant_corr.dir.back()!='\\') quant_corr.dir += "/";
    quant_corr.xc_gain=read_csv_matrix_flat(quant_corr.dir+"myfx_xc_gain.csv");
    quant_corr.ac0_gain=read_csv_matrix_flat(quant_corr.dir+"myfx_ac0_gain.csv");
    quant_corr.ac1_gain=read_csv_matrix_flat(quant_corr.dir+"myfx_ac1_gain.csv");
    quant_corr.ac0_offset=read_csv_matrix_flat(quant_corr.dir+"myfx_ac0_offset.csv");
    quant_corr.ac1_offset=read_csv_matrix_flat(quant_corr.dir+"myfx_ac1_offset.csv");
    quant_corr.loaded=true;
}

void validate_quant_corr_matrix(const std::vector<double>& matrix,const char *name,size_t expected){
    if(matrix.size()!=expected){
        std::ostringstream oss;
        oss<<"quantization correction matrix "<<name<<" has "<<matrix.size()
           <<" values, expected "<<expected<<" (= channel_num*nfft)";
        throw std::runtime_error(oss.str());
    }
    for(size_t i=0;i<matrix.size();i++){
        if(!std::isfinite(matrix[i])){
            std::ostringstream oss;
            oss<<"quantization correction matrix "<<name<<" contains non-finite value at index "<<i;
            throw std::runtime_error(oss.str());
        }
    }
}

void validate_quant_corr_matrices(){
    if(!cfg.quant_corr) return;
    if(!quant_corr.loaded) load_quant_corr_matrices();
    size_t expected=(size_t)cfg.channel_num*(size_t)cfg.nfft;
    validate_quant_corr_matrix(quant_corr.xc_gain,"myfx_xc_gain.csv",expected);
    validate_quant_corr_matrix(quant_corr.ac0_gain,"myfx_ac0_gain.csv",expected);
    validate_quant_corr_matrix(quant_corr.ac1_gain,"myfx_ac1_gain.csv",expected);
    validate_quant_corr_matrix(quant_corr.ac0_offset,"myfx_ac0_offset.csv",expected);
    validate_quant_corr_matrix(quant_corr.ac1_offset,"myfx_ac1_offset.csv",expected);
}

static void input(const std::string& path) {
    const auto run=myfx::read_input(path);

    obs.a0.dirname=run.a.directory;
    obs.a0.vdifprefix=run.a.prefix;
    obs.a0.vdifsuffix=run.a.suffix;
    obs.a1.dirname=run.b.directory;
    obs.a1.vdifprefix=run.b.prefix;
    obs.a1.vdifsuffix=run.b.suffix;
    obs.a0.single_file=!run.a.filename.empty();
    obs.a0.single_file_name=run.a.filename;
    obs.a1.single_file=!run.b.filename.empty();
    obs.a1.single_file_name=run.b.filename;
    obs.a0.vdif_start=run.first_file;
    obs.a1.vdif_start=run.first_file;
    obs.comm.vdif_num=run.last_file-run.first_file+1;
    cfg.a0_channel=run.a.channels;
    cfg.a1_channel=run.b.channels;

    obs.comm.sampleFreq=run.sample_rate_mhz*1e6;
    obs.comm.freq=run.center_frequency_ghz*1e9;
    cfg.calc_duration=run.integration_s;
    cfg.maxmen_duration=run.chunk_s;
    cfg.nfft=run.fft_size;
    cfg.has_ref_time=run.has_reference_time;
    cfg.ref_mjd=run.reference_mjd;
    cfg.ref_second=run.reference_second;
    cfg.start_time=run.start_s;
    cfg.duration=run.end_s-run.start_s;
    cfg.addwindow=run.window;
    cfg.quant_corr=run.quantization_correction;
    quant_corr=QuantCorrParams{};
    quant_corr.dir=run.quantization_directory;

    std::copy(run.a.delay_model.begin(),run.a.delay_model.end(),obs.a0.d_coeff);
    std::copy(run.b.delay_model.begin(),run.b.delay_model.end(),obs.a1.d_coeff);
    obs.a0.d_coeff[0]-=run.a.delay_offset_s;
    obs.a1.d_coeff[0]-=run.b.delay_offset_s;
    obs.a0.d_coeff[1]-=run.a.delay_rate_ps_per_s*1e-12;
    obs.a1.d_coeff[1]-=run.b.delay_rate_ps_per_s*1e-12;
    std::fill(obs.comm.u_coeff,obs.comm.u_coeff+6,0.0);
    std::fill(obs.comm.v_coeff,obs.comm.v_coeff+6,0.0);
    std::fill(obs.comm.w_coeff,obs.comm.w_coeff+6,0.0);

    swout.dir=run.output_directory;
    swout.prefix=run.output_prefix;
    swout.duration=run.output_file_duration_s;
}

double quintic_fit(double *c, double t) {
    return c[0]+t*(c[1]+t*(c[2]+t*(c[3]+t*(c[4]+t*c[5]))));
}

int gcd_int(int a,int b){
    while(b!=0){
        int r=a%b;
        a=b;
        b=r;
    }
    return a<0?-a:a;
}

long floor_to_multiple(long value,long multiple){
    if(multiple<=1) return value;
    long rem=value%multiple;
    if(rem<0) rem+=multiple;
    return value-rem;
}

long byte_aligned_piece_start(long piece_start,int bits_per_time){
    int bit_gcd=gcd_int(bits_per_time,8);
    int sample_align=8/bit_gcd;
    return floor_to_multiple(piece_start,sample_align);
}
void normalize_mjd_second(int *mjd,double *second){
    while(*second>=86400.0){
        *second-=86400.0;
        (*mjd)++;
    }
    while(*second<0.0){
        *second+=86400.0;
        (*mjd)--;
    }
}

double seconds_between(int mjd1,double second1,int mjd0,double second0){
    normalize_mjd_second(&mjd1,&second1);
    normalize_mjd_second(&mjd0,&second0);
    return (double)(mjd1-mjd0)*86400.0 + (second1-second0);
}

double ref_to_ant_start_seconds(const VDIFAntennParams *va){
    return seconds_between(obs.comm.mjd,obs.comm.second,va->mjd,va->second);
}

long samples_per_file(const VDIFAntennParams *va){
    return (long)va->frame_num*obs.comm.frame_data_num;
}

double compute_total_duration(const VDIFAntennParams *va){
    long long total_frames=0;
    long frame_total_bytes=VDIF_HEADER_BYTES+obs.comm.frame_bytes;
    for(size_t i=0;i<va->vdifnamelist.size();i++){
        std::string filepath=va->dirname+va->vdifnamelist[i];
        FILE *file=checked_fopen(filepath,"rb");
        fseek(file,0,SEEK_END);
        long file_size=ftell(file);
        fclose(file);
        total_frames+=file_size/frame_total_bytes;
    }
    return (double)total_frames*obs.comm.frame_data_num/obs.comm.sampleFreq;
}

//获取vdif基本信息
void read_vdif_header_one(VDIFAntennParams *va,bool set_common){
    //打开文件并且检测大小
    str_buf=va->dirname+va->vdifnamelist[0];
    FILE *file=checked_fopen(str_buf,"rb");
    fseek(file,0,SEEK_END);
    long file_size=ftell(file);
    //读取头部信息
    rewind(file);
    vdif_header header;
    if(fread(&header,VDIF_HEADER_BYTES,1,file)!=1){
        fclose(file);
        throw std::runtime_error("failed to read VDIF header from "+str_buf);
    }
    int nbit=getVDIFBitsPerSample(&header);
    int channel_num=getVDIFNumChannels(&header);
    bool is_complex=getVDIFComplex(&header);
    int frame_bytes=getVDIFFrameBytes(&header)-VDIF_HEADER_BYTES;
    int a=32/nbit>>is_complex;//字包含数据量
    int frame_data_num=(frame_bytes/4)*a/channel_num;//一帧单通道数据量
    int frame_num=file_size/(frame_bytes+VDIF_HEADER_BYTES);
    va->mjd=getVDIFFrameMJD(&header);
    va->second=(double)getVDIFFrameSecond(&header)+(double)getVDIFFrameNumber(&header)*frame_data_num/obs.comm.sampleFreq;
    normalize_mjd_second(&va->mjd,&va->second);
    va->frame_num=frame_num;
    va->file_duration=(double)frame_num*frame_data_num/obs.comm.sampleFreq;
    if(set_common){
        obs.comm.nbit=nbit;
        obs.comm.channel_num=channel_num;
        obs.comm.isComplex=is_complex;
        obs.comm.frame_bytes=frame_bytes;
        obs.comm.frame_data_num=frame_data_num;
        obs.comm.duration=va->file_duration;
        obs.comm.frame_num=frame_num;
    }
    else if(nbit!=obs.comm.nbit || channel_num!=obs.comm.channel_num ||
            is_complex!=obs.comm.isComplex || frame_bytes!=obs.comm.frame_bytes ||
            frame_data_num!=obs.comm.frame_data_num){
        throw std::runtime_error("VDIF stream formats do not match");
    }
    fclose(file);
}

void read_vdif_header(){
    read_vdif_header_one(&obs.a0,true);
    read_vdif_header_one(&obs.a1,false);
    obs.a0.total_duration=compute_total_duration(&obs.a0);
    obs.a1.total_duration=compute_total_duration(&obs.a1);
    if(cfg.has_ref_time){
        obs.comm.mjd=cfg.ref_mjd;
        obs.comm.second=cfg.ref_second;
        normalize_mjd_second(&obs.comm.mjd,&obs.comm.second);
    }
    else if(seconds_between(obs.a0.mjd,obs.a0.second,obs.a1.mjd,obs.a1.second)>=0.0){
        obs.comm.mjd=obs.a0.mjd;
        obs.comm.second=obs.a0.second;
    }
    else{
        obs.comm.mjd=obs.a1.mjd;
        obs.comm.second=obs.a1.second;
    }
}
//预读取vdif文件
void read_vdif(struct VDIFAntennParams *va,double start_time,double duration,double *read_start_time){
    int sample_component_num=obs.comm.channel_num<<obs.comm.isComplex;
    int bits_per_time=obs.comm.nbit*sample_component_num;
    double ref_to_ant=ref_to_ant_start_seconds(va);
    double ant_start_time=ref_to_ant+start_time;
    long piece_start=llround((ant_start_time+quintic_fit(va->d_coeff,start_time))*obs.comm.sampleFreq);
    piece_start=byte_aligned_piece_start(piece_start,bits_per_time);
    *read_start_time=piece_start/obs.comm.sampleFreq-ref_to_ant;
    long piece_end=llround((ant_start_time+duration+quintic_fit(va->d_coeff,start_time+duration))*obs.comm.sampleFreq);
    if(piece_start<0 || piece_end<=piece_start){
        std::ostringstream oss;
        oss<<"invalid VDIF read range for "<<va->dirname
           <<" start="<<start_time<<" duration="<<duration
           <<" ref_to_ant="<<ref_to_ant
           <<" piece_start="<<piece_start<<" piece_end="<<piece_end;
        throw std::runtime_error(oss.str());
    }
    long piece_num=piece_end-piece_start;//总共读取片数
    long file_piece_num=samples_per_file(va);
    int file_n=piece_start/file_piece_num;//起始文件序号
    long file_piece_start=piece_start-file_n*file_piece_num;//起始片
    signed char *addr=va->data;
    long read_piece_num;
    thread_local FILE *cached_file=NULL;
    thread_local std::string cached_path;
    //printf("读取总片数:%ld ",piece_num);//一片为同一时刻所有通道包含的数据
    while(piece_num>0){
        //printf("#文件%d 起始片:%ld ",file_n,file_piece_start);
        if(file_n<0 || file_n>=(int)va->vdifnamelist.size()){
            std::ostringstream oss;
            oss<<"VDIF read outside file list: file index "<<file_n
               <<" for "<<va->dirname<<" at start "<<start_time;
            throw std::runtime_error(oss.str());
        }
        std::string filepath=va->dirname+va->vdifnamelist[file_n];
        if(cached_file==NULL || cached_path!=filepath){
            if(cached_file!=NULL) fclose(cached_file);
            cached_file=checked_fopen(filepath,"rb");
            cached_path=filepath;
        }
        read_piece_num=(piece_num<file_piece_num-file_piece_start)?piece_num:file_piece_num-file_piece_start;
        long frame_start=file_piece_start/obs.comm.frame_data_num;
        long frame_end=(file_piece_start+read_piece_num-1)/obs.comm.frame_data_num;
        long frame_span=frame_end-frame_start+1;
        long frame_total_bytes=VDIF_HEADER_BYTES+obs.comm.frame_bytes;
        thread_local std::vector<signed char> file_buf;
        file_buf.resize(frame_span*frame_total_bytes);
        if(fseek(cached_file,frame_start*frame_total_bytes,SEEK_SET)!=0){
            perror(filepath.c_str());
            throw std::runtime_error("failed to seek VDIF file");
        }
        size_t got=fread(file_buf.data(),1,file_buf.size(),cached_file);
        if(got!=file_buf.size()){
            perror(filepath.c_str());
            throw std::runtime_error("failed to read VDIF file");
        }
        long copied_piece_num=0;
        while(copied_piece_num<read_piece_num){
            long abs_piece=file_piece_start+copied_piece_num;
            long frame_index=abs_piece/obs.comm.frame_data_num;
            long frame_piece_offset=abs_piece%obs.comm.frame_data_num;
            long copy_piece_num=std::min((long)(read_piece_num-copied_piece_num),
                                         (long)obs.comm.frame_data_num-frame_piece_offset);
            long frame_buf_offset=(frame_index-frame_start)*frame_total_bytes;
            long data_offset=frame_buf_offset+VDIF_HEADER_BYTES+(frame_piece_offset*bits_per_time)/8;
            long copy_bytes=(copy_piece_num*bits_per_time+7)/8;
            memcpy(addr,file_buf.data()+data_offset,copy_bytes);
            addr+=copy_bytes;
            copied_piece_num+=copy_piece_num;
        }
        piece_num-=read_piece_num;
        file_piece_start=0;
        file_n++;
        continue;
#if 0
        long frame_start=file_piece_start/obs.comm.frame_data_num;
        long frame_end=(file_piece_start+read_piece_num-1)/obs.comm.frame_data_num;
        fseek(file,(frame_start+1)*VDIF_HEADER_BYTES+file_piece_start*a,SEEK_SET);
        header_bytes=(frame_end-frame_start)*VDIF_HEADER_BYTES;
        //printf("读取片数:%ld ",read_piece_num);
        read_bytes=read_piece_num*a+header_bytes;
        fread(addr,read_bytes,1,file);
        fclose(file);
        piece_num-=read_piece_num;
        //头帧去除头部重整数据
        header_bytes=0;
        frame_piece_start=file_piece_start%obs.comm.frame_data_num;
        read_piece_num-=(obs.comm.frame_data_num-frame_piece_start);
        addr+=(obs.comm.frame_data_num-frame_piece_start)*a;
        //中间帧去除头部重整数据
        read_bytes=obs.comm.frame_bytes;
        while(read_piece_num>obs.comm.frame_data_num){
            header_bytes+=VDIF_HEADER_BYTES;
            memmove(addr,addr+header_bytes,read_bytes);
            read_piece_num-=obs.comm.frame_data_num;
            addr+=read_bytes;
        }
        //尾帧去除头部重整数据
        if(read_piece_num>0){
            read_bytes=read_piece_num*a;
            memmove(addr,addr+VDIF_HEADER_BYTES,read_bytes);
            addr+=read_bytes;
        }
        file_piece_start=0;
        file_n++;
#endif
    }
    //printf("\n");
}
void read_vdif_data(struct VDIFAntennParams *va,long start_data,int data_num,cufftDoubleComplex *data){
    static const double lut2bit[4]={-3.0,-1.0,1.0,3.0};
    int sample_component_num=obs.comm.channel_num<<obs.comm.isComplex;
    int component_index=va->channel_index<<obs.comm.isComplex;

    if(obs.comm.nbit==8&&obs.comm.isComplex){
        long addr=start_data*sample_component_num+component_index;
        for(int i=0;i<data_num;i++){
            data[i].x=va->data[addr];
            data[i].y=va->data[addr+1]; 
            addr+=sample_component_num;
        }
        return;
    }

    if(obs.comm.nbit==8&&!obs.comm.isComplex){
        long addr=start_data*sample_component_num+component_index;
        for(int i=0;i<data_num;i++){
            data[i].x=va->data[addr];
            data[i].y=0.0;
            addr+=sample_component_num;
        }
        return;
    }

    if(obs.comm.nbit==2&&obs.comm.isComplex){
        for(int i=0;i<data_num;i++){
            long sample_index=start_data+i;
            long bit_offset=(sample_index*sample_component_num+component_index)*2;
            unsigned char byte0=(unsigned char)va->data[bit_offset>>3];
            int shift0=bit_offset&7;
            int code0=(byte0>>shift0)&0x3;

            long bit_offset1=bit_offset+2;
            unsigned char byte1=(unsigned char)va->data[bit_offset1>>3];
            int shift1=bit_offset1&7;
            int code1=(byte1>>shift1)&0x3;

            data[i].x=lut2bit[code0];
            data[i].y=lut2bit[code1];
        }
        return;
    }

    if(obs.comm.nbit==2&&!obs.comm.isComplex){
        for(int i=0;i<data_num;i++){
            long sample_index=start_data+i;
            long bit_offset=(sample_index*sample_component_num+component_index)*2;
            unsigned char byte0=(unsigned char)va->data[bit_offset>>3];
            int shift0=bit_offset&7;
            int code0=(byte0>>shift0)&0x3;

            data[i].x=lut2bit[code0];
            data[i].y=0.0;
        }
        return;
    }

    for(int i=0;i<data_num;i++){
        data[i].x=0;
        data[i].y=0;
    }
}
//输出为SWIN文件
std::vector<float2> swin_data;//缓存类型转换后数据
void write_swin(cufftDoubleComplex *data) {    
    fwrite(&swin_h,74,1,swout.file);
    for(int i=0;i<cfg.nfft;i++){
        swin_data[i].x=(float)data[i].x;
        swin_data[i].y=(float)data[i].y;
    }
    fwrite(swin_data.data(),8*cfg.nfft,1,swout.file);
}
//小数比特时延补偿
__device__ double decode_2bit(unsigned char code){
    return (code==0)?-3.0:((code==1)?-1.0:((code==2)?1.0:3.0));
}
__global__ void unpack_vdif(const signed char *raw,cufftDoubleComplex *out,const long *sample_idx,
                            const double *win,int data_num,int nfft,int chan,int nchan,
                            int nbit,int is_complex,int add_win){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=data_num) return;
    int fft_id=idx/nfft;
    int sample_in_fft=idx%nfft;
    long sample=sample_idx[fft_id]+sample_in_fft;
    int comp_num=nchan<<is_complex;
    int comp_idx=chan<<is_complex;
    double x=0.0,y=0.0;

    if(nbit==8&&is_complex){
        long addr=sample*comp_num+comp_idx;
        x=(double)raw[addr];
        y=(double)raw[addr+1];
    }
    else if(nbit==8&&!is_complex){
        long addr=sample*comp_num+comp_idx;
        x=(double)raw[addr];
        y=0.0;
    }
    else if(nbit==2&&is_complex){
        long bit0=(sample*comp_num+comp_idx)*2;
        unsigned char b0=(unsigned char)raw[bit0>>3];
        x=decode_2bit((b0>>(bit0&7))&0x3);

        long bit1=bit0+2;
        unsigned char b1=(unsigned char)raw[bit1>>3];
        y=decode_2bit((b1>>(bit1&7))&0x3);
    }
    else if(nbit==2&&!is_complex){
        long bit0=(sample*comp_num+comp_idx)*2;
        unsigned char b0=(unsigned char)raw[bit0>>3];
        x=decode_2bit((b0>>(bit0&7))&0x3);
        y=0.0;
    }

    if(add_win){
        double w=win[sample_in_fft];
        x*=w;
        y*=w;
    }
    out[idx]=make_cuDoubleComplex(x,y);
}
__global__ void frac_shift(cufftDoubleComplex *data,int data_num,int nfft,double *n_){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx<data_num){
        int i=idx%nfft;
        int j=idx/nfft;
        cufftDoubleComplex e;
        double x=2*PI*n_[j]/nfft;
        x *= (i <= nfft/2) ? i : (i - nfft);
        e.x=cos(x);e.y=sin(x);
        data[idx]=cuCmul(data[idx],e);
    }
}
//条纹反转
__global__ void fringe_stop(cufftDoubleComplex *data,int data_num,int nfft,double f,double *delay){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx<data_num){
        int j=idx/nfft;
        cufftDoubleComplex e;
        double x=2*PI*delay[j]*f;
        e.x=cos(x);e.y=sin(x);
        data[idx]=cuCmul(data[idx],e);
    }
}
//互相关
__global__ void corr_mul(cufftDoubleComplex *fft0,cufftDoubleComplex *fft1,int data_num,cufftDoubleComplex *fft_c){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx<data_num)
        fft_c[idx]=cuCmul(fft0[idx],cuConj(fft1[idx]));
}
//累加(未优化为规约求和)
__global__ void sum(cufftDoubleComplex *data,int nfft,long fft_num){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx<nfft){
        for(int i=nfft;i<fft_num*nfft;i+=nfft){
            data[idx].x+=data[idx+i].x;
            data[idx].y+=data[idx+i].y;
        }
    }
}
//相位矫正
__global__ void sum_stage1(cufftDoubleComplex *data,cufftDoubleComplex *partial,int nfft,long fft_num,int tile_num){
    int freq=blockIdx.x*blockDim.x+threadIdx.x;
    int tile=blockIdx.y;
    if(freq>=nfft) return;
    long start=(long)tile*tile_num;
    long end=start+tile_num;
    if(end>fft_num) end=fft_num;
    double sx=0.0,sy=0.0;
    for(long t=start;t<end;t++){
        cufftDoubleComplex val=data[t*nfft+freq];
        sx+=val.x;
        sy+=val.y;
    }
    partial[tile*nfft+freq]=make_cuDoubleComplex(sx,sy);
}
__global__ void sum_stage2(cufftDoubleComplex *partial,cufftDoubleComplex *out,int nfft,int partial_num){
    int freq=blockIdx.x*blockDim.x+threadIdx.x;
    if(freq>=nfft) return;
    double sx=0.0,sy=0.0;
    for(int p=0;p<partial_num;p++){
        cufftDoubleComplex val=partial[p*nfft+freq];
        sx+=val.x;
        sy+=val.y;
    }
    out[freq]=make_cuDoubleComplex(sx,sy);
}
__global__ void phase_correction_kernel(cufftDoubleComplex* spectrum, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // 1. 获取参考点（假设是第0个元素）的相位
        // 注意：实际应用中通常先由一个线程读取 spectrum[0] 存入 shared memory
        double phi_ref = atan2(cuCimag(spectrum[0]), cuCreal(spectrum[0]));

        // 2. 计算当前频点的相位旋转因子 e^(-j * phi_ref)
        double sin_val, cos_val;
        sincos(-phi_ref, &sin_val, &cos_val); // 使用硬件加速的三角函数
        cuDoubleComplex rot = make_cuDoubleComplex(cos_val, sin_val);

        // 3. 执行复数乘法：Z_new = Z * rot
        spectrum[idx] = cuCmul(spectrum[idx], rot);
    }
}
//拟合计算
__device__ double d_quintic_fit(double *c, double t) {
    return c[0]+t*(c[1]+t*(c[2]+t*(c[3]+t*(c[4]+t*c[5]))));
}
std::vector<double> make_window(size_t N) {
    std::vector<double> window(N);
    for (size_t n = 0; n < N; ++n) {
        // 布莱克曼窗标准公式
        window[n] = 0.42 
                 - 0.5 * cos(2 * PI * n / (N - 1)) 
                 + 0.08 * cos(4 * PI * n / (N - 1));
    }
    return window;
}
std::vector<double> apply_window(const std::vector<double>& signal, const std::vector<double>& window) {
    size_t N = signal.size();
    std::vector<double> signal_windowed(N);
    for (size_t i = 0; i < N; ++i) {
        signal_windowed[i] = signal[i] * window[i]; // 核心：逐点相乘
    }
    return signal_windowed;
}
////////////////////////////
cufftHandle plan0=0,plan1=0;
long fft_plan_batch=0;
long gpu_fft_capacity=0;
std::vector<cufftDoubleComplex> spec_xc,spec_ac0,spec_ac1;
std::vector<cufftDoubleComplex> spec_xc_alt,spec_ac0_alt,spec_ac1_alt;
std::vector<cufftDoubleComplex> spec_xc_sum,spec_ac0_sum,spec_ac1_sum;
std::vector<double> frac0,frac1;
std::vector<double> delay0,delay1;
std::vector<long> sample0,sample1;
std::vector<double> frac0_alt,frac1_alt;
std::vector<double> delay0_alt,delay1_alt;
std::vector<long> sample0_alt,sample1_alt;
std::vector<double> win;
//gpu端
cudaStream_t stream0,stream1;
cudaStream_t stream_h2d0,stream_h2d1;
cudaStream_t stream_xc,stream_ac0,stream_ac1;
cufftDoubleComplex *d_time0,*d_time1;
cufftDoubleComplex *d_time0_alt,*d_time1_alt;
cufftDoubleComplex *d_spec_xc,*d_spec_ac0,*d_spec_ac1;
cufftDoubleComplex *d_spec_xc_alt,*d_spec_ac0_alt,*d_spec_ac1_alt;
cufftDoubleComplex *d_part_xc,*d_part_ac0,*d_part_ac1;
cufftDoubleComplex *d_part_xc_alt,*d_part_ac0_alt,*d_part_ac1_alt;
signed char *d_raw0,*d_raw1;
signed char *d_raw0_alt,*d_raw1_alt;
signed char *raw0_alt,*raw1_alt;
double *d_frac0,*d_frac1;
double *d_delay0,*d_delay1;
long *d_sample0,*d_sample1;
double *d_frac0_alt,*d_frac1_alt;
double *d_delay0_alt,*d_delay1_alt;
long *d_sample0_alt,*d_sample1_alt;
double *d_win;
__device__ double d_dr_coeff0[6],d_dr_coeff1[6];

void ensure_fft_plans(long fft_num){
    if(fft_num<=0) throw std::runtime_error("invalid FFT batch size");
    if(fft_plan_batch==fft_num) return;
    if(plan0) CHECK_CUFFT(cufftDestroy(plan0));
    if(plan1) CHECK_CUFFT(cufftDestroy(plan1));
    plan0=0;
    plan1=0;
    CHECK_CUFFT(cufftPlan1d(&plan0,cfg.nfft,CUFFT_Z2Z,fft_num));
    CHECK_CUFFT(cufftPlan1d(&plan1,cfg.nfft,CUFFT_Z2Z,fft_num));
    fft_plan_batch=fft_num;
}
//一次积分计算
void calc_cpu(double read_start_time0,double read_start_time1,double start_time,long fft_num,
              long *sample0_buf=NULL,long *sample1_buf=NULL,double *frac0_buf=NULL,double *frac1_buf=NULL,
              double *delay0_buf=NULL,double *delay1_buf=NULL){
    if(sample0_buf==NULL) sample0_buf=sample0.data();
    if(sample1_buf==NULL) sample1_buf=sample1.data();
    if(frac0_buf==NULL) frac0_buf=frac0.data();
    if(frac1_buf==NULL) frac1_buf=frac1.data();
    if(delay0_buf==NULL) delay0_buf=delay0.data();
    if(delay1_buf==NULL) delay1_buf=delay1.data();
    
    ////初始化
    double start_data0=(start_time-read_start_time0)*obs.comm.sampleFreq;
    double start_data1=(start_time-read_start_time1)*obs.comm.sampleFreq;
    int a=0;
    double b=0;
    ////运行
    for(int i=0;i<fft_num;i++){
        double s_data=start_data0+a;
        delay0_buf[i]=quintic_fit(obs.a0.d_coeff,start_time+b);
        s_data+=delay0_buf[i]*obs.comm.sampleFreq;
        long s_d=llround(s_data);
        sample0_buf[i]=s_d;
        frac0_buf[i]=s_data-s_d;//小数bit
        
        s_data=start_data1+a;
        delay1_buf[i]=quintic_fit(obs.a1.d_coeff,start_time+b);
        s_data+=delay1_buf[i]*obs.comm.sampleFreq;
        s_d=llround(s_data);
        sample1_buf[i]=s_d;
        frac1_buf[i]=s_data-s_d;//小数bit
        a+=cfg.nfft;
        b+=cfg.fft_duration;
    }
}
static cudaEvent_t evt0_ready, evt1_ready, evt0_ready_alt, evt1_ready_alt;
static cudaEvent_t evt_h2d0_done, evt_h2d1_done, evt_h2d0_done_alt, evt_h2d1_done_alt;
static cudaEvent_t evt_xc_done, evt_ac0_done, evt_ac1_done;
static cudaEvent_t evt_xc_done_alt, evt_ac0_done_alt, evt_ac1_done_alt;
void sync_result(int buf_idx=0){
    CHECK_CUDA(cudaEventSynchronize((buf_idx==0)?evt_xc_done:evt_xc_done_alt));
    CHECK_CUDA(cudaEventSynchronize((buf_idx==0)?evt_ac0_done:evt_ac0_done_alt));
    CHECK_CUDA(cudaEventSynchronize((buf_idx==0)?evt_ac1_done:evt_ac1_done_alt));
}
void accum_result(int buf_idx=0){
    cufftDoubleComplex *xc=(buf_idx==0)?spec_xc.data():spec_xc_alt.data();
    cufftDoubleComplex *ac0=(buf_idx==0)?spec_ac0.data():spec_ac0_alt.data();
    cufftDoubleComplex *ac1=(buf_idx==0)?spec_ac1.data():spec_ac1_alt.data();
    for(int i=0;i<cfg.nfft;i++){
        spec_xc_sum[i].x+=xc[i].x;
        spec_xc_sum[i].y+=xc[i].y;
        spec_ac0_sum[i].x+=ac0[i].x;
        spec_ac0_sum[i].y+=ac0[i].y;
        spec_ac1_sum[i].x+=ac1[i].x;
        spec_ac1_sum[i].y+=ac1[i].y;
    }
}
void upload_gpu_chunk(long fft_num,signed char *raw0=NULL,signed char *raw1=NULL,int dev_buf=0,
                      long *sample0_buf=NULL,long *sample1_buf=NULL,double *frac0_buf=NULL,double *frac1_buf=NULL,
                      double *delay0_buf=NULL,double *delay1_buf=NULL){
    if(raw0==0) raw0=obs.a0.data;
    if(raw1==0) raw1=obs.a1.data;
    if(sample0_buf==NULL) sample0_buf=sample0.data();
    if(sample1_buf==NULL) sample1_buf=sample1.data();
    if(frac0_buf==NULL) frac0_buf=frac0.data();
    if(frac1_buf==NULL) frac1_buf=frac1.data();
    if(delay0_buf==NULL) delay0_buf=delay0.data();
    if(delay1_buf==NULL) delay1_buf=delay1.data();
    signed char *cur_d_raw0=(dev_buf==0)?d_raw0:d_raw0_alt;
    signed char *cur_d_raw1=(dev_buf==0)?d_raw1:d_raw1_alt;
    long *cur_d_sample0=(dev_buf==0)?d_sample0:d_sample0_alt;
    long *cur_d_sample1=(dev_buf==0)?d_sample1:d_sample1_alt;
    double *cur_d_frac0=(dev_buf==0)?d_frac0:d_frac0_alt;
    double *cur_d_frac1=(dev_buf==0)?d_frac1:d_frac1_alt;
    double *cur_d_delay0=(dev_buf==0)?d_delay0:d_delay0_alt;
    double *cur_d_delay1=(dev_buf==0)?d_delay1:d_delay1_alt;
    cudaEvent_t cur_h2d0_done=(dev_buf==0)?evt_h2d0_done:evt_h2d0_done_alt;
    cudaEvent_t cur_h2d1_done=(dev_buf==0)?evt_h2d1_done:evt_h2d1_done_alt;

    long last0=sample0_buf[fft_num-1]+cfg.nfft;
    long last1=sample1_buf[fft_num-1]+cfg.nfft;
    long raw_samples=(last0>last1)?last0:last1;
    long raw_bytes=raw_samples*obs.comm.nbit*(obs.comm.channel_num<<obs.comm.isComplex);
    raw_bytes=(raw_bytes+7)/8+16;
    CHECK_CUDA(cudaMemcpyAsync(cur_d_raw0,raw0,raw_bytes,cudaMemcpyHostToDevice,stream_h2d0));
    CHECK_CUDA(cudaMemcpyAsync(cur_d_raw1,raw1,raw_bytes,cudaMemcpyHostToDevice,stream_h2d1));
    CHECK_CUDA(cudaMemcpyAsync(cur_d_sample0,sample0_buf,fft_num*sizeof(long),cudaMemcpyHostToDevice,stream_h2d0));
    CHECK_CUDA(cudaMemcpyAsync(cur_d_sample1,sample1_buf,fft_num*sizeof(long),cudaMemcpyHostToDevice,stream_h2d1));
    CHECK_CUDA(cudaMemcpyAsync(cur_d_frac0,frac0_buf,fft_num*sizeof(double),cudaMemcpyHostToDevice,stream_h2d0));
    CHECK_CUDA(cudaMemcpyAsync(cur_d_frac1,frac1_buf,fft_num*sizeof(double),cudaMemcpyHostToDevice,stream_h2d1));
    CHECK_CUDA(cudaMemcpyAsync(cur_d_delay0,delay0_buf,fft_num*sizeof(double),cudaMemcpyHostToDevice,stream_h2d0));
    CHECK_CUDA(cudaMemcpyAsync(cur_d_delay1,delay1_buf,fft_num*sizeof(double),cudaMemcpyHostToDevice,stream_h2d1));
    CHECK_CUDA(cudaEventRecord(cur_h2d0_done,stream_h2d0));
    CHECK_CUDA(cudaEventRecord(cur_h2d1_done,stream_h2d1));
}
void calc_gpu_ready(long fft_num,int dev_buf=0,
                    bool retain_individual=false){
    long data_num=fft_num*cfg.nfft;
    ensure_fft_plans(fft_num);
    long *cur_d_sample0=(dev_buf==0)?d_sample0:d_sample0_alt;
    long *cur_d_sample1=(dev_buf==0)?d_sample1:d_sample1_alt;
    double *cur_d_frac0=(dev_buf==0)?d_frac0:d_frac0_alt;
    double *cur_d_frac1=(dev_buf==0)?d_frac1:d_frac1_alt;
    double *cur_d_delay0=(dev_buf==0)?d_delay0:d_delay0_alt;
    double *cur_d_delay1=(dev_buf==0)?d_delay1:d_delay1_alt;
    signed char *cur_d_raw0=(dev_buf==0)?d_raw0:d_raw0_alt;
    signed char *cur_d_raw1=(dev_buf==0)?d_raw1:d_raw1_alt;
    cufftDoubleComplex *cur_d_time0=(dev_buf==0)?d_time0:d_time0_alt;
    cufftDoubleComplex *cur_d_time1=(dev_buf==0)?d_time1:d_time1_alt;
    cufftDoubleComplex *cur_d_spec_xc=(dev_buf==0)?d_spec_xc:d_spec_xc_alt;
    cufftDoubleComplex *cur_d_spec_ac0=(dev_buf==0)?d_spec_ac0:d_spec_ac0_alt;
    cufftDoubleComplex *cur_d_spec_ac1=(dev_buf==0)?d_spec_ac1:d_spec_ac1_alt;
    cufftDoubleComplex *cur_d_part_xc=(dev_buf==0)?d_part_xc:d_part_xc_alt;
    cufftDoubleComplex *cur_d_part_ac0=(dev_buf==0)?d_part_ac0:d_part_ac0_alt;
    cufftDoubleComplex *cur_d_part_ac1=(dev_buf==0)?d_part_ac1:d_part_ac1_alt;
    cufftDoubleComplex *host_xc=(dev_buf==0)?spec_xc.data():spec_xc_alt.data();
    cufftDoubleComplex *host_ac0=(dev_buf==0)?spec_ac0.data():spec_ac0_alt.data();
    cufftDoubleComplex *host_ac1=(dev_buf==0)?spec_ac1.data():spec_ac1_alt.data();
    cudaEvent_t cur_h2d0_done=(dev_buf==0)?evt_h2d0_done:evt_h2d0_done_alt;
    cudaEvent_t cur_h2d1_done=(dev_buf==0)?evt_h2d1_done:evt_h2d1_done_alt;
    cudaEvent_t cur_evt0=(dev_buf==0)?evt0_ready:evt0_ready_alt;
    cudaEvent_t cur_evt1=(dev_buf==0)?evt1_ready:evt1_ready_alt;
    cudaEvent_t cur_xc_done=(dev_buf==0)?evt_xc_done:evt_xc_done_alt;
    cudaEvent_t cur_ac0_done=(dev_buf==0)?evt_ac0_done:evt_ac0_done_alt;
    cudaEvent_t cur_ac1_done=(dev_buf==0)?evt_ac1_done:evt_ac1_done_alt;

    static int block_size=512,grid_size;
    CHECK_CUDA(cudaStreamWaitEvent(stream0,cur_h2d0_done,0));
    CHECK_CUDA(cudaStreamWaitEvent(stream1,cur_h2d1_done,0));
    grid_size=(data_num+block_size-1)/block_size;
    unpack_vdif<<<grid_size,block_size,0,stream0>>>(cur_d_raw0,cur_d_time0,cur_d_sample0,d_win,data_num,cfg.nfft,
        obs.a0.channel_index,obs.comm.channel_num,obs.comm.nbit,obs.comm.isComplex,cfg.addwindow);
    unpack_vdif<<<grid_size,block_size,0,stream1>>>(cur_d_raw1,cur_d_time1,cur_d_sample1,d_win,data_num,cfg.nfft,
        obs.a1.channel_index,obs.comm.channel_num,obs.comm.nbit,obs.comm.isComplex,cfg.addwindow);
    CHECK_CUDA(cudaGetLastError());
    //FS条纹反转
    grid_size=(data_num+block_size-1)/block_size;
    fringe_stop<<<grid_size,block_size,0,stream0>>>(cur_d_time0,data_num,cfg.nfft,obs.comm.freq,cur_d_delay0);
    fringe_stop<<<grid_size,block_size,0,stream1>>>(cur_d_time1,data_num,cfg.nfft,obs.comm.freq,cur_d_delay1);
    CHECK_CUDA(cudaGetLastError());
    //FFT
    CHECK_CUFFT(cufftSetStream(plan0, stream0));
    CHECK_CUFFT(cufftExecZ2Z(plan0,cur_d_time0,cur_d_time0,CUFFT_FORWARD));
    CHECK_CUFFT(cufftSetStream(plan1, stream1));
    CHECK_CUFFT(cufftExecZ2Z(plan1,cur_d_time1,cur_d_time1,CUFFT_FORWARD));
    //FSTC小数比特时延补偿
    grid_size=(data_num+block_size-1)/block_size;
    frac_shift<<<grid_size,block_size,0,stream0>>>(cur_d_time0,data_num,cfg.nfft,cur_d_frac0);
    frac_shift<<<grid_size,block_size,0,stream1>>>(cur_d_time1,data_num,cfg.nfft,cur_d_frac1);
    CHECK_CUDA(cudaGetLastError());
    //等待以上完成
    CHECK_CUDA(cudaEventRecord(cur_evt0, stream0));
    CHECK_CUDA(cudaEventRecord(cur_evt1, stream1));
    CHECK_CUDA(cudaStreamWaitEvent(stream_xc, cur_evt0, 0));
    CHECK_CUDA(cudaStreamWaitEvent(stream_xc, cur_evt1, 0));
    CHECK_CUDA(cudaStreamWaitEvent(stream_ac0, cur_evt0, 0));
    CHECK_CUDA(cudaStreamWaitEvent(stream_ac1, cur_evt1, 0));
    //相关
    grid_size=(data_num+block_size-1)/block_size;
    corr_mul<<<grid_size,block_size,0,stream_xc>>>(cur_d_time0,cur_d_time1,data_num,cur_d_spec_xc);
    corr_mul<<<grid_size,block_size,0,stream_ac0>>>(cur_d_time0,cur_d_time0,data_num,cur_d_spec_ac0);
    corr_mul<<<grid_size,block_size,0,stream_ac1>>>(cur_d_time1,cur_d_time1,data_num,cur_d_spec_ac1);
    CHECK_CUDA(cudaGetLastError());
    // 短积分批处理保留每个FFT的独立频谱；长积分仍走原有的GPU累加。
    if(retain_individual){
        CHECK_CUDA(cudaEventRecord(cur_xc_done,stream_xc));
        CHECK_CUDA(cudaEventRecord(cur_ac0_done,stream_ac0));
        CHECK_CUDA(cudaEventRecord(cur_ac1_done,stream_ac1));
        return;
    }

    //累加
    grid_size=(cfg.nfft+block_size-1)/block_size;
    int sum_tile_num=256;
    int partial_num=(fft_num+sum_tile_num-1)/sum_tile_num;
    dim3 sum_grid(grid_size,partial_num);
    sum_stage1<<<sum_grid,block_size,0,stream_xc>>>(cur_d_spec_xc,cur_d_part_xc,cfg.nfft,fft_num,sum_tile_num);
    sum_stage1<<<sum_grid,block_size,0,stream_ac0>>>(cur_d_spec_ac0,cur_d_part_ac0,cfg.nfft,fft_num,sum_tile_num);
    sum_stage1<<<sum_grid,block_size,0,stream_ac1>>>(cur_d_spec_ac1,cur_d_part_ac1,cfg.nfft,fft_num,sum_tile_num);
    sum_stage2<<<grid_size,block_size,0,stream_xc>>>(cur_d_part_xc,cur_d_spec_xc,cfg.nfft,partial_num);
    sum_stage2<<<grid_size,block_size,0,stream_ac0>>>(cur_d_part_ac0,cur_d_spec_ac0,cfg.nfft,partial_num);
    sum_stage2<<<grid_size,block_size,0,stream_ac1>>>(cur_d_part_ac1,cur_d_spec_ac1,cfg.nfft,partial_num);
    CHECK_CUDA(cudaGetLastError());
    //phase_correction_kernel<<<grid_size,block_size,0,stream_xc>>>(d_spec_xc,cfg.nfft);
    //返回数据并调换正负域位置
    static int nfft_half=cfg.nfft/2;
    static int nfft_half_sizeof_cufftDoubleComplex=nfft_half*sizeof(cufftDoubleComplex);
    CHECK_CUDA(cudaMemcpyAsync(host_xc,cur_d_spec_xc+nfft_half,nfft_half_sizeof_cufftDoubleComplex,cudaMemcpyDeviceToHost,stream_xc));
    CHECK_CUDA(cudaMemcpyAsync(host_xc+nfft_half,cur_d_spec_xc,nfft_half_sizeof_cufftDoubleComplex,cudaMemcpyDeviceToHost,stream_xc));
    CHECK_CUDA(cudaMemcpyAsync(host_ac0,cur_d_spec_ac0+nfft_half,nfft_half_sizeof_cufftDoubleComplex,cudaMemcpyDeviceToHost,stream_ac0));
    CHECK_CUDA(cudaMemcpyAsync(host_ac0+nfft_half,cur_d_spec_ac0,nfft_half_sizeof_cufftDoubleComplex,cudaMemcpyDeviceToHost,stream_ac0));
    CHECK_CUDA(cudaMemcpyAsync(host_ac1,cur_d_spec_ac1+nfft_half,nfft_half_sizeof_cufftDoubleComplex,cudaMemcpyDeviceToHost,stream_ac1));
    CHECK_CUDA(cudaMemcpyAsync(host_ac1+nfft_half,cur_d_spec_ac1,nfft_half_sizeof_cufftDoubleComplex,cudaMemcpyDeviceToHost,stream_ac1));
    CHECK_CUDA(cudaEventRecord(cur_xc_done,stream_xc));
    CHECK_CUDA(cudaEventRecord(cur_ac0_done,stream_ac0));
    CHECK_CUDA(cudaEventRecord(cur_ac1_done,stream_ac1));
}
void calc_gpu(long fft_num,signed char *raw0=NULL,signed char *raw1=NULL,int dev_buf=0){
    upload_gpu_chunk(fft_num,raw0,raw1,dev_buf);
    calc_gpu_ready(fft_num,dev_buf);
}
//一次swin计算结果
double full_program_read_time=0;
struct ChunkJob{
    double start_time;
    double duration;
    double read_start_time0;
    double read_start_time1;
    long fft_num;
    int buf_idx;
    bool valid;
};

class FixedThreadPool{
public:
    explicit FixedThreadPool(int n):stop(false){
        for(int i=0;i<n;i++){
            workers.emplace_back([this](){
                while(true){
                    std::function<void()> task;
                    {
                        std::unique_lock<std::mutex> lock(mtx);
                        cv.wait(lock,[this](){ return stop || !tasks.empty(); });
                        if(stop && tasks.empty()) return;
                        task=std::move(tasks.front());
                        tasks.pop_front();
                    }
                    task();
                }
            });
        }
    }

    ~FixedThreadPool(){
        {
            std::lock_guard<std::mutex> lock(mtx);
            stop=true;
        }
        cv.notify_all();
        for(size_t i=0;i<workers.size();i++){
            if(workers[i].joinable()) workers[i].join();
        }
    }

    template<class F>
    std::future<void> enqueue(F f){
        auto task=std::make_shared<std::packaged_task<void()>>(f);
        std::future<void> result=task->get_future();
        {
            std::lock_guard<std::mutex> lock(mtx);
            tasks.push_back([task](){ (*task)(); });
        }
        cv.notify_one();
        return result;
    }

private:
    std::vector<std::thread> workers;
    std::deque<std::function<void()> > tasks;
    std::mutex mtx;
    std::condition_variable cv;
    bool stop;
};

FixedThreadPool& read_thread_pool(){
    static FixedThreadPool pool(2);
    return pool;
}

FixedThreadPool& prefetch_thread_pool(){
    static FixedThreadPool pool(1);
    return pool;
}

bool prepare_chunk_host(ChunkJob *job,double start_time,double duration_left,int buf_idx,
                        signed char *raw0_main,signed char *raw1_main,double *read_time,
                        const VDIFAntennParams *base_a0,const VDIFAntennParams *base_a1){
    if(duration_left<=cfg.fft_duration){
        job->valid=false;
        return false;
    }
    double calc_duration=(duration_left>cfg.maxmen_duration)?cfg.maxmen_duration:duration_left;
    long calc_fft_num=floor(calc_duration/cfg.fft_duration);
    calc_duration=calc_fft_num*cfg.fft_duration;
    if(calc_fft_num<=0 || calc_duration<=0){
        job->valid=false;
        return false;
    }

    signed char *cur_raw0=(buf_idx==0)?raw0_main:raw0_alt;
    signed char *cur_raw1=(buf_idx==0)?raw1_main:raw1_alt;
    VDIFAntennParams read_a0=*base_a0;
    VDIFAntennParams read_a1=*base_a1;
    read_a0.data=cur_raw0;
    read_a1.data=cur_raw1;

    auto t0=std::chrono::steady_clock::now();
    auto read0=read_thread_pool().enqueue([read_a0,start_time,calc_duration,job]() mutable {
        read_vdif(&read_a0,start_time,calc_duration,&job->read_start_time0);
    });
    auto read1=read_thread_pool().enqueue([read_a1,start_time,calc_duration,job]() mutable {
        read_vdif(&read_a1,start_time,calc_duration,&job->read_start_time1);
    });
    read0.get();
    read1.get();
    double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
    *read_time+=elapsed;
    full_program_read_time+=elapsed;

    long *sample0_buf=(buf_idx==0)?sample0.data():sample0_alt.data();
    long *sample1_buf=(buf_idx==0)?sample1.data():sample1_alt.data();
    double *frac0_buf=(buf_idx==0)?frac0.data():frac0_alt.data();
    double *frac1_buf=(buf_idx==0)?frac1.data():frac1_alt.data();
    double *delay0_buf=(buf_idx==0)?delay0.data():delay0_alt.data();
    double *delay1_buf=(buf_idx==0)?delay1.data():delay1_alt.data();
    calc_cpu(job->read_start_time0,job->read_start_time1,start_time,calc_fft_num,
             sample0_buf,sample1_buf,frac0_buf,frac1_buf,delay0_buf,delay1_buf);
    job->start_time=start_time;
    job->duration=calc_duration;
    job->fft_num=calc_fft_num;
    job->buf_idx=buf_idx;
    job->valid=true;
    return true;
}

void upload_prepared_chunk(const ChunkJob *job,signed char *raw0_main,signed char *raw1_main){
    if(!job->valid) return;
    signed char *cur_raw0=(job->buf_idx==0)?raw0_main:raw0_alt;
    signed char *cur_raw1=(job->buf_idx==0)?raw1_main:raw1_alt;
    long *sample0_buf=(job->buf_idx==0)?sample0.data():sample0_alt.data();
    long *sample1_buf=(job->buf_idx==0)?sample1.data():sample1_alt.data();
    double *frac0_buf=(job->buf_idx==0)?frac0.data():frac0_alt.data();
    double *frac1_buf=(job->buf_idx==0)?frac1.data():frac1_alt.data();
    double *delay0_buf=(job->buf_idx==0)?delay0.data():delay0_alt.data();
    double *delay1_buf=(job->buf_idx==0)?delay1.data():delay1_alt.data();
    upload_gpu_chunk(job->fft_num,cur_raw0,cur_raw1,job->buf_idx,
                     sample0_buf,sample1_buf,frac0_buf,frac1_buf,delay0_buf,delay1_buf);
}

void add_channel_sum(int ch,int buf_idx,std::vector<cufftDoubleComplex>& sum_xc,
                     std::vector<cufftDoubleComplex>& sum_ac0,
                     std::vector<cufftDoubleComplex>& sum_ac1){
    cufftDoubleComplex *xc=(buf_idx==0)?spec_xc.data():spec_xc_alt.data();
    cufftDoubleComplex *ac0=(buf_idx==0)?spec_ac0.data():spec_ac0_alt.data();
    cufftDoubleComplex *ac1=(buf_idx==0)?spec_ac1.data():spec_ac1_alt.data();
    int off=ch*cfg.nfft;
    for(int i=0;i<cfg.nfft;i++){
        sum_xc[off+i].x+=xc[i].x;
        sum_xc[off+i].y+=xc[i].y;
        sum_ac0[off+i].x+=ac0[i].x;
        sum_ac0[off+i].y+=ac0[i].y;
        sum_ac1[off+i].x+=ac1[i].x;
        sum_ac1[off+i].y+=ac1[i].y;
    }
}

double quant_factor(const std::vector<double>& matrix,int ch,int freq){
    size_t idx=(size_t)ch*cfg.nfft+freq;
    return matrix[idx];
}

double quant_offset(const std::vector<double>& matrix,int ch,int freq){
    size_t idx=(size_t)ch*cfg.nfft+freq;
    return matrix[idx];
}

void apply_quant_correction(int ch){
    if(!cfg.quant_corr) return;
    for(int i=0;i<cfg.nfft;i++){
        double f_xc=quant_factor(quant_corr.xc_gain,ch,i);
        double f_ac0=quant_factor(quant_corr.ac0_gain,ch,i);
        double f_ac1=quant_factor(quant_corr.ac1_gain,ch,i);
        double b_ac0=quant_offset(quant_corr.ac0_offset,ch,i);
        double b_ac1=quant_offset(quant_corr.ac1_offset,ch,i);
        spec_xc[i].x*=f_xc; spec_xc[i].y*=f_xc;
        spec_ac0[i].x*=f_ac0; spec_ac0[i].y*=f_ac0;
        spec_ac1[i].x*=f_ac1; spec_ac1[i].y*=f_ac1;
        spec_ac0[i].x+=b_ac0;
        spec_ac1[i].x+=b_ac1;
    }
}

void write_channel_swin(int ch,double mid_time,long total_fft_num,
                        std::vector<cufftDoubleComplex>& sum_xc,
                        std::vector<cufftDoubleComplex>& sum_ac0,
                        std::vector<cufftDoubleComplex>& sum_ac1){
    int off=ch*cfg.nfft;
    double scale=1.0/total_fft_num/cfg.nfft/cfg.nfft;
    for(int i=0;i<cfg.nfft;i++){
        spec_xc[i].x=sum_xc[off+i].x*scale;
        spec_xc[i].y=sum_xc[off+i].y*scale;
        spec_ac0[i].x=sum_ac0[off+i].x*scale;
        spec_ac0[i].y=sum_ac0[off+i].y*scale;
        spec_ac1[i].x=sum_ac1[off+i].x*scale;
        spec_ac1[i].y=sum_ac1[off+i].y*scale;
    }
    if(cfg.addwindow){
        for(int i=0;i<cfg.nfft;i++){
            spec_xc[i].x*=4.1; spec_xc[i].y*=4.1;
            spec_ac0[i].x*=4.1; spec_ac0[i].y*=4.1;
            spec_ac1[i].x*=4.1; spec_ac1[i].y*=4.1;
        }
    }

    apply_quant_correction(ch);
    swin_h.freq_index=ch;
    swin_h.u=quintic_fit(obs.comm.u_coeff,mid_time);
    swin_h.v=quintic_fit(obs.comm.v_coeff,mid_time);
    swin_h.w=quintic_fit(obs.comm.w_coeff,mid_time);
    swin_h.baseline_num=258;
    write_swin(spec_xc.data());
    swin_h.u=0; swin_h.v=0; swin_h.w=0;
    swin_h.baseline_num=257;
    write_swin(spec_ac0.data());
    swin_h.baseline_num=514;
    write_swin(spec_ac1.data());
}

static void copy_individual_spectra(int buf_idx,long first_fft,long fft_count,
                                    std::vector<cufftDoubleComplex>& xc,
                                    std::vector<cufftDoubleComplex>& ac0,
                                    std::vector<cufftDoubleComplex>& ac1){
    if(first_fft<0 || fft_count<=0 || first_fft+fft_count>gpu_fft_capacity)
        throw std::runtime_error("individual spectrum copy outside GPU batch");
    size_t count=(size_t)fft_count*(size_t)cfg.nfft;
    size_t bytes=count*sizeof(cufftDoubleComplex);
    cufftDoubleComplex *src_xc=(buf_idx==0)?d_spec_xc:d_spec_xc_alt;
    cufftDoubleComplex *src_ac0=(buf_idx==0)?d_spec_ac0:d_spec_ac0_alt;
    cufftDoubleComplex *src_ac1=(buf_idx==0)?d_spec_ac1:d_spec_ac1_alt;
    xc.resize(count);
    ac0.resize(count);
    ac1.resize(count);
    CHECK_CUDA(cudaMemcpy(xc.data(),src_xc+(size_t)first_fft*cfg.nfft,bytes,cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ac0.data(),src_ac0+(size_t)first_fft*cfg.nfft,bytes,cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ac1.data(),src_ac1+(size_t)first_fft*cfg.nfft,bytes,cudaMemcpyDeviceToHost));
}

static void set_swin_time(double mid_time){
    swin_h.mjd=obs.comm.mjd;
    swin_h.second=obs.comm.second+mid_time;
    while(swin_h.second>=86400){
        swin_h.second-=86400;
        swin_h.mjd+=1;
    }
}

// Write one integration assembled from its unaveraged FFT spectra.
static void write_individual_channel_swin(int ch,double mid_time,
                                          const cufftDoubleComplex *xc,
                                          const cufftDoubleComplex *ac0,
                                          const cufftDoubleComplex *ac1,
                                          long fft_per_integration){
    double scale=1.0/fft_per_integration/cfg.nfft/cfg.nfft;
    int half=cfg.nfft/2;
    for(int i=0;i<cfg.nfft;i++){
        int src=(i+half)%cfg.nfft;
        cufftDoubleComplex sum_xc={0,0},sum_ac0={0,0},sum_ac1={0,0};
        for(long fft=0;fft<fft_per_integration;fft++){
            long offset=fft*cfg.nfft+src;
            sum_xc.x+=xc[offset].x; sum_xc.y+=xc[offset].y;
            sum_ac0.x+=ac0[offset].x; sum_ac0.y+=ac0[offset].y;
            sum_ac1.x+=ac1[offset].x; sum_ac1.y+=ac1[offset].y;
        }
        spec_xc[i].x=sum_xc.x*scale;
        spec_xc[i].y=sum_xc.y*scale;
        spec_ac0[i].x=sum_ac0.x*scale;
        spec_ac0[i].y=sum_ac0.y*scale;
        spec_ac1[i].x=sum_ac1.x*scale;
        spec_ac1[i].y=sum_ac1.y*scale;
    }
    if(cfg.addwindow){
        for(int i=0;i<cfg.nfft;i++){
            spec_xc[i].x*=4.1; spec_xc[i].y*=4.1;
            spec_ac0[i].x*=4.1; spec_ac0[i].y*=4.1;
            spec_ac1[i].x*=4.1; spec_ac1[i].y*=4.1;
        }
    }

    swin_h.freq_index=ch;
    swin_h.u=quintic_fit(obs.comm.u_coeff,mid_time);
    swin_h.v=quintic_fit(obs.comm.v_coeff,mid_time);
    swin_h.w=quintic_fit(obs.comm.w_coeff,mid_time);
    swin_h.baseline_num=258;
    write_swin(spec_xc.data());
    swin_h.u=0; swin_h.v=0; swin_h.w=0;
    swin_h.baseline_num=257;
    write_swin(spec_ac0.data());
    swin_h.baseline_num=514;
    write_swin(spec_ac1.data());
}

void run1_fixed(double start_time,double duration,double swin_mid_time=-1.0){
    if(start_time<obs.comm.s_time) start_time=obs.comm.s_time;
    if(start_time>obs.comm.e_time) duration=0;
    else if(start_time+duration>obs.comm.e_time) duration=obs.comm.e_time-start_time;
    if(duration<=cfg.fft_duration) return;

    double mid_time=(swin_mid_time>=0.0)?swin_mid_time:(start_time+duration/2);
    printf("relative start:%f duration:%f\n",start_time,duration);

    set_swin_time(mid_time);

    signed char *raw0_main=obs.a0.data;
    signed char *raw1_main=obs.a1.data;
    VDIFAntennParams base_a0=obs.a0;
    VDIFAntennParams base_a1=obs.a1;
    double run_time_start=now_sec();
    std::vector<cufftDoubleComplex> sum_xc(cfg.channel_num*cfg.nfft);
    std::vector<cufftDoubleComplex> sum_ac0(cfg.channel_num*cfg.nfft);
    std::vector<cufftDoubleComplex> sum_ac1(cfg.channel_num*cfg.nfft);
    for(size_t i=0;i<sum_xc.size();i++){
        sum_xc[i].x=0; sum_xc[i].y=0;
        sum_ac0[i].x=0; sum_ac0[i].y=0;
        sum_ac1[i].x=0; sum_ac1[i].y=0;
    }

    double read_time=0;
    double calc_time=0;
    long total_fft_num=0;
    double next_start=start_time;
    double left=duration;
    int next_buf=0;
    ChunkJob cur,next;

    prepare_chunk_host(&cur,next_start,left,next_buf,raw0_main,raw1_main,&read_time,&base_a0,&base_a1);
    if(cur.valid){
        next_start+=cur.duration;
        left-=cur.duration;
        next_buf=1-next_buf;
        total_fft_num+=cur.fft_num;
        upload_prepared_chunk(&cur,raw0_main,raw1_main);
    }

    while(cur.valid){
        next.valid=false;
        std::future<void> prefetch_future;
        bool has_prefetch=false;

        if(left>cfg.fft_duration){
            double task_start=next_start;
            double task_left=left;
            int task_buf=next_buf;
            has_prefetch=true;
            prefetch_future=prefetch_thread_pool().enqueue([&,task_start,task_left,task_buf](){
                prepare_chunk_host(&next,task_start,task_left,task_buf,raw0_main,raw1_main,&read_time,&base_a0,&base_a1);
            });
        }

        for(int ch=0;ch<cfg.channel_num;ch++){
            obs.a0.channel_index=cfg.a0_channel[ch];
            obs.a1.channel_index=cfg.a1_channel[ch];
            printf("\rremaining:%f channel:%d",left,ch); fflush(stdout);

            double launch_t=now_sec();
            calc_gpu_ready(cur.fft_num,cur.buf_idx);
            calc_time+=now_sec()-launch_t;

            double wait_t=now_sec();
            sync_result(cur.buf_idx);
            add_channel_sum(ch,cur.buf_idx,sum_xc,sum_ac0,sum_ac1);
            calc_time+=now_sec()-wait_t;
        }

        if(has_prefetch){
            prefetch_future.get();
            if(next.valid){
                next_start+=next.duration;
                left-=next.duration;
                next_buf=1-next_buf;
                total_fft_num+=next.fft_num;
                upload_prepared_chunk(&next,raw0_main,raw1_main);
            }
        }
        cur=next;
    }

    for(int ch=0;ch<cfg.channel_num;ch++){
        write_channel_swin(ch,mid_time,total_fft_num,sum_xc,sum_ac0,sum_ac1);
    }

    obs.a0.data=raw0_main;
    obs.a1.data=raw1_main;
    printf("\ntime:%fs (read:%fs calc:%fs)\n",now_sec()-run_time_start,read_time,calc_time);
}

void run_pipeline_legacy(double start_time,double duration){
    double t=start_time;
    double left=duration;
    while(left>EPS){
        double nominal_integ=(left>cfg.calc_duration)?cfg.calc_duration:left;
        long fft_num=floor(nominal_integ/cfg.fft_duration);
        double calc_integ=fft_num*cfg.fft_duration;
        if(calc_integ<=0) break;
        double swin_mid_time=t+nominal_integ/2;
        int mjd=obs.comm.mjd;
        double sec=obs.comm.second+t;
        while(sec>=86400){
            sec-=86400;
            mjd++;
        }
        printf("integration start set: rel=%f mjd=%d second=%f nominal_duration=%f calc_duration=%f\n",
               t,mjd,sec,nominal_integ,calc_integ);
        run1_fixed(t,calc_integ,swin_mid_time);
        t+=nominal_integ;
        left-=nominal_integ;
    }
}

static long individual_batch_fft_limit(){
    // Use the same GPU-batch duration as long integrations. gpu_fft_capacity
    // is reduced earlier only when device memory cannot hold the requested batch.
    return gpu_fft_capacity;
}

static bool run_short_integrations_batched(double start_time,double duration,long fft_per_integration){
    const double integration_duration=fft_per_integration*cfg.fft_duration;
    const double tolerance=0.25*cfg.fft_duration;
    if(fft_per_integration<=0 ||
       fabs(cfg.calc_duration-integration_duration)>tolerance ||
       start_time<obs.comm.s_time-tolerance ||
       start_time+duration>obs.comm.e_time+tolerance ||
       cfg.channel_num!=1) return false;

    long batch_fft_limit=individual_batch_fft_limit();
    if(batch_fft_limit<fft_per_integration) return false;

    long outputs_per_batch=std::max(1L,batch_fft_limit/fft_per_integration);
    long full_outputs=(long)floor((duration+tolerance)/integration_duration);
    if(full_outputs<=0) return false;

    printf("short-integration batch mode: %ld FFT/integration, up to %ld integrations/batch\n",
           fft_per_integration,outputs_per_batch);

    double t=start_time;
    long outputs_left=full_outputs;
    while(outputs_left>0){
        long output_count=std::min(outputs_left,outputs_per_batch);
        long batch_fft=output_count*fft_per_integration;
        double batch_duration=batch_fft*cfg.fft_duration;
        ChunkJob job={};
        double read_time=0.0;
        if(!prepare_chunk_host(&job,t,batch_duration,0,obs.a0.data,obs.a1.data,
                               &read_time,&obs.a0,&obs.a1) || job.fft_num!=batch_fft){
            throw std::runtime_error("failed to prepare complete short-integration batch");
        }

        upload_prepared_chunk(&job,obs.a0.data,obs.a1.data);
        obs.a0.channel_index=cfg.a0_channel[0];
        obs.a1.channel_index=cfg.a1_channel[0];
        calc_gpu_ready(job.fft_num,job.buf_idx,true);
        sync_result(job.buf_idx);

        std::vector<cufftDoubleComplex> output_xc,output_ac0,output_ac1;
        for(long output=0;output<output_count;output++){
            double mid_time=t+(output+0.5)*integration_duration;
            set_swin_time(mid_time);
            copy_individual_spectra(job.buf_idx,output*fft_per_integration,
                                    fft_per_integration,output_xc,output_ac0,output_ac1);
            write_individual_channel_swin(0,mid_time,output_xc.data(),
                output_ac0.data(),output_ac1.data(),fft_per_integration);
        }

        printf("\rshort batch: start=%f duration=%f outputs=%ld",t,batch_duration,output_count);
        fflush(stdout);
        t+=batch_duration;
        outputs_left-=output_count;
    }
    printf("\n");

    double remaining=duration-full_outputs*integration_duration;
    if(remaining>cfg.fft_duration) run_pipeline_legacy(t,remaining);
    return true;
}

void run_pipeline(double start_time,double duration){
    long fft_per_integration=(long)floor(cfg.calc_duration/cfg.fft_duration+1.0e-12);
    if(run_short_integrations_batched(start_time,duration,fft_per_integration)) return;
    run_pipeline_legacy(start_time,duration);
}
int seekfile(DIR *dir,std::string& str){
    struct dirent *entry;
    rewinddir(dir);
    while((entry=readdir(dir))!=NULL){
        if (strstr(entry->d_name,str.c_str())!=NULL){
            str=entry->d_name;
            return 1;
        }
    }
    return 0;
}
int getMiddleStringNumber(const  std::string& s, const  std::string& pre, const  std::string& post) {
    size_t prePos = s.find(pre);
    if (prePos ==  std::string::npos) return -1; 
    size_t start = prePos + pre.length();
    size_t postPos = s.find(post, start);
    if (postPos ==  std::string::npos) return -1;
    
    try{
        return stoi(s.substr(start, postPos - start));
    }
    catch(const std::exception&){
        return -1;
    }
}
void get_filenamelist(DIR *dir, struct VDIFAntennParams *va){
    std::vector<std::string> vdifnamelist_buf;
    struct dirent *entry;
    rewinddir(dir);
    while((entry=readdir(dir))!=NULL)
        if (strcmp(entry->d_name, ".") != 0 && strcmp(entry->d_name, "..") != 0)
            vdifnamelist_buf.push_back(entry->d_name);
    std::vector<std::pair<int,std::string> > matched;
    int n;
    for(int i=0;i<vdifnamelist_buf.size();i++){
        n=getMiddleStringNumber(vdifnamelist_buf[i],va->vdifprefix,va->vdifsuffix);
        if(n>=va->vdif_start&&n<va->vdif_start+obs.comm.vdif_num){
            matched.push_back(std::make_pair(n,vdifnamelist_buf[i]));
        }
    }
    std::sort(matched.begin(),matched.end(),
              [](const std::pair<int,std::string>& a,const std::pair<int,std::string>& b){
                  return a.first<b.first;
              });
    va->vdifnamelist.clear();
    int last_n=-1;
    for(size_t i=0;i<matched.size();i++){
        if(matched[i].first==last_n) continue;
        va->vdifnamelist.push_back(matched[i].second);
        last_n=matched[i].first;
    }
    if(va->vdifnamelist.empty()){
        std::ostringstream oss;
        oss<<"no VDIF files matched in "<<va->dirname;
        throw std::runtime_error(oss.str());
    }
}
/////////////////////////////////////////////////////////
static void print_usage() {
    puts("Usage: myfx_gpu [--batch | --check-config] CONFIG");
    puts("A positional configuration runs with confirmation. The local default is input.txt.");
    puts("--batch runs without prompts and rejects existing outputs.");
    puts("--check-config validates settings without reading VDIF data or starting CUDA.");
}

int main(int argc, char *argv[]){
    try{
    const std::string first_arg=argc>1?argv[1]:"input.txt";
    const bool check_only=first_arg=="--check-config";
    const bool batch=first_arg=="--batch";
    if(argc==2 && (first_arg=="--help" || first_arg=="-h")){
        print_usage();
        return 0;
    }
    if(((batch || check_only) && argc!=3) ||
       (!(batch || check_only) && (argc>2 || (!first_arg.empty() && first_arg[0]=='-')))){
        print_usage();
        return 2;
    }
    const std::string inputfilename=(batch || check_only)?argv[2]:first_arg;
    int i,j;
load_configuration:
    input(inputfilename);
    if(check_only){
        puts("Configuration is valid.");
        return 0;
    }
    puts("Configuration loaded.");
    ////初始化
    //备用
    cfg.channel_num=(int)std::min(cfg.a0_channel.size(),cfg.a1_channel.size());
    if(cfg.channel_num<=0) throw std::runtime_error("no valid channel pairs configured");
    cfg.fft_duration=(double)cfg.nfft/obs.comm.sampleFreq;
    validate_quant_corr_matrices();
    //生成文件索引表
    DIR *dir0,*dir1;
    obs.a0.vdifnamelist.clear();
    obs.a1.vdifnamelist.clear();
    if(obs.a0.single_file){
        obs.a0.vdifnamelist.push_back(obs.a0.single_file_name);
    }else{
        if((dir0=opendir(obs.a0.dirname.c_str()))==NULL){
            throw std::runtime_error("cannot open station A recording directory");
        }
        get_filenamelist(dir0,&obs.a0);
        closedir(dir0);
    }
    if(obs.a1.single_file){
        obs.a1.vdifnamelist.push_back(obs.a1.single_file_name);
    }else{
        if((dir1=opendir(obs.a1.dirname.c_str()))==NULL){
            throw std::runtime_error("cannot open station B recording directory");
        }
        get_filenamelist(dir1,&obs.a1);
        closedir(dir1);
    }
    obs.comm.vdif_num=(int)std::min(obs.a0.vdifnamelist.size(),obs.a1.vdifnamelist.size());
    if(obs.comm.vdif_num<=0) throw std::runtime_error("no matched VDIF file pairs");
    obs.a0.vdifnamelist.resize(obs.comm.vdif_num);
    obs.a1.vdifnamelist.resize(obs.comm.vdif_num);
    //获取vdif基本信息
    read_vdif_header();
    //时延补偿后文件实际有效计算时间范围
    double fft_time=(double)cfg.nfft/obs.comm.sampleFreq;
    double ref_to_a0=ref_to_ant_start_seconds(&obs.a0);
    double ref_to_a1=ref_to_ant_start_seconds(&obs.a1);
    double s_time0=-ref_to_a0-quintic_fit(obs.a0.d_coeff,0.0);
    double s_time1=-ref_to_a1-quintic_fit(obs.a1.d_coeff,0.0);
    double e_time0=obs.a0.total_duration-ref_to_a0-
                   quintic_fit(obs.a0.d_coeff,obs.a0.total_duration-ref_to_a0);
    double e_time1=obs.a1.total_duration-ref_to_a1-
                   quintic_fit(obs.a1.d_coeff,obs.a1.total_duration-ref_to_a1);
    obs.comm.s_time=std::max(0.0,std::max(s_time0,s_time1));
    obs.comm.e_time=std::min(e_time0,e_time1);
    //时长修正为积分时长倍数
    if(cfg.start_time+cfg.calc_duration<obs.comm.s_time)cfg.start_time=floor(obs.comm.s_time/cfg.calc_duration)*cfg.calc_duration;
    if(cfg.start_time+cfg.duration>obs.comm.e_time)cfg.duration=obs.comm.e_time-cfg.start_time;
    ////信息显示
    std::cout<<"所要使用文件列表"<<std::endl;
    for(i=0;i<obs.comm.vdif_num;i++)
        std::cout<<std::to_string(i)+":"+obs.a0.vdifnamelist[i]+" "+obs.a1.vdifnamelist[i]<<std::endl;
    std::cout<<"所属文件夹"<<std::endl;
    std::cout<<obs.a0.dirname<<std::endl;
    std::cout<<obs.a1.dirname<<std::endl;
    printf("\n");

    printf("配置预览\n");
    if(obs.a0.single_file||obs.a1.single_file){
        if(obs.a0.single_file) printf("vdif0单文件模式：%s\n",obs.a0.single_file_name.c_str());
        if(obs.a1.single_file) printf("vdif1单文件模式：%s\n",obs.a1.single_file_name.c_str());
        printf("文件数：%dx2\n",obs.comm.vdif_num);
    }else{
        printf("起始文件序号：%d %d 文件数：%dx2\n",obs.a0.vdif_start,obs.a1.vdif_start,obs.comm.vdif_num);
    }
    printf("数据总有效时间(s)：%f~%f\n",obs.comm.s_time,obs.comm.e_time);
    printf("单帧数据字节数：%d\n",obs.comm.frame_bytes);
    printf("实数/复数：%s\n",obs.comm.isComplex?"复数":"实数");
    printf("量化位数：%d\n",obs.comm.nbit);
    printf("通道数：%d\n",obs.comm.channel_num);
    printf("采样率(Hz)：%f\n",obs.comm.sampleFreq);
    printf("参考起始时刻：mjd:%d sec:%f\n",obs.comm.mjd,obs.comm.second);
    printf("vdif0起始时刻：mjd:%d sec:%f ref_offset:%f total:%f\n",
           obs.a0.mjd,obs.a0.second,ref_to_ant_start_seconds(&obs.a0),obs.a0.total_duration);
    printf("vdif1起始时刻：mjd:%d sec:%f ref_offset:%f total:%f\n",
           obs.a1.mjd,obs.a1.second,ref_to_ant_start_seconds(&obs.a1),obs.a1.total_duration);
    printf("\n");

    printf("vdif0通道序号：");
    for(i=0;i<cfg.a0_channel.size();i++)
        printf("%d ",cfg.a0_channel[i]);
    printf("\n");
    printf("vdif1通道序号：");
    for(i=0;i<cfg.a1_channel.size();i++)
        printf("%d ",cfg.a1_channel[i]);
    printf("\n");
    printf("FFT点数：%d\n",cfg.nfft);
    printf("积分时间(s)：%f\n",cfg.calc_duration);
    printf("单批计算最大时长：%lf\n",cfg.maxmen_duration);
    printf("相对计算范围(s)：%f~%f\n",cfg.start_time,cfg.start_time+cfg.duration);
    printf("是否量化补偿:%s",cfg.quant_corr?"是":"否");
    if(cfg.quant_corr){
        printf(" 参数路径:%s",quant_corr.dir.c_str());
        printf(" 矩阵元素数:%zu",quant_corr.xc_gain.size());
    }
    printf("\n");
    printf("\n");

    printf("vdif0设定时延(s):%.3e\n",-obs.a0.d_coeff[0]);
    printf("vdif1设定时延(s):%.3e\n",obs.a1.d_coeff[0]);
    printf("vdif0设定时延率(ps/s):%.3e\n",-obs.a0.d_coeff[1]*1e12);
    printf("vdif1设定时延率(ps/s):%.3e\n",-obs.a1.d_coeff[1]*1e12);
    printf("vdif0时延模型");
    for(i=0;i<6;i++)
        printf("%.3e ",obs.a0.d_coeff[i]);
    printf("\n");
    printf("vdif1时延模型");
    for(i=0;i<6;i++)
        printf("%.3e ",obs.a1.d_coeff[i]);
    printf("\n");

    printf("swin文件最大时长：%fs\n",swout.duration);
    printf("预计生成swin文件个数：%d\n",(int)ceil(cfg.duration/swout.duration));
    printf("swin文件存放路径：%s\n",swout.dir.c_str());
    ensure_dir_exists(swout.dir);
    if((dir0=opendir(swout.dir.c_str()))!=NULL) {//检查是否存在重名swin文件
        j=0;
        for(i=0;i<(int)ceil(cfg.duration/swout.duration);i++){
            str_buf=swout.prefix+'_'+std::to_string(i)+".swin";
            if(seekfile(dir0,str_buf)) j++;
        }
        closedir(dir0);
        if(j>0 && batch) throw std::runtime_error("output files already exist; choose a new directory or prefix");
        if(j>0) printf("%d output files already exist and will be overwritten if you confirm.\n",j);
    }

    if(!batch){
        std::string response;
        for(;;){
            std::cout<<"Press Enter to run, or r to reload the configuration."<<std::endl;
            if(!std::getline(std::cin,response)) throw std::runtime_error("confirmation required");
            if(response=="r") goto load_configuration;
            if(response.empty()) break;
        }
    }
    //分配空间
    double d;
    if(cfg.maxmen_duration<cfg.calc_duration)d=cfg.maxmen_duration;//运行
    else d=cfg.calc_duration;
    long calc_data_num=d*obs.comm.sampleFreq;//一次计算要使用的数据量
    long fft_num=calc_data_num/cfg.nfft;//一次计算最多fft次数
    size_t gpu_free=0,gpu_total=0;
    CHECK_CUDA(cudaMemGetInfo(&gpu_free,&gpu_total));
    size_t fixed_gpu_bytes=cfg.nfft*sizeof(double);
    double raw_bytes_per_fft=ceil((double)cfg.nfft*obs.comm.nbit
                                 *(obs.comm.channel_num<<obs.comm.isComplex)/8.0)*4.0;
    double bytes_per_fft=(double)cfg.nfft*sizeof(cufftDoubleComplex)*12.0
                        + (double)(6*sizeof(double)+2*sizeof(long))*2.0
                        + raw_bytes_per_fft
                        + (double)cfg.nfft*sizeof(cufftDoubleComplex)*6.0/256.0;
    long max_fft_by_mem=(long)((gpu_free*0.75-fixed_gpu_bytes)/bytes_per_fft);
    if(max_fft_by_mem<1){
        throw std::runtime_error("not enough GPU memory for one FFT chunk");
    }
    if(fft_num>max_fft_by_mem){
        fft_num=max_fft_by_mem;
        calc_data_num=fft_num*cfg.nfft;
        d=(double)calc_data_num/obs.comm.sampleFreq;
        cfg.maxmen_duration=d;
        printf("GPU memory limited single-batch duration to %f s (%ld FFTs)\n",d,fft_num);
    }
    if(fft_num<=0) throw std::runtime_error("invalid FFT chunk size");
    gpu_fft_capacity=fft_num;
    int max_sum_partial_num=(fft_num+255)/256;

    sample0.resize(fft_num);
    sample1.resize(fft_num);
    frac0.resize(fft_num);
    frac1.resize(fft_num);
    delay0.resize(fft_num);
    delay1.resize(fft_num);
    sample0_alt.resize(fft_num);
    sample1_alt.resize(fft_num);
    frac0_alt.resize(fft_num);
    frac1_alt.resize(fft_num);
    delay0_alt.resize(fft_num);
    delay1_alt.resize(fft_num);
    spec_xc.resize(cfg.nfft);
    spec_ac0.resize(cfg.nfft);
    spec_ac1.resize(cfg.nfft);
    spec_xc_alt.resize(cfg.nfft);
    spec_ac0_alt.resize(cfg.nfft);
    spec_ac1_alt.resize(cfg.nfft);
    spec_xc_sum.resize(cfg.nfft);
    spec_ac0_sum.resize(cfg.nfft);
    spec_ac1_sum.resize(cfg.nfft);
    swin_data.resize(cfg.nfft);
    long read_buffer_bits=(long)ceil((d+0.005)*obs.comm.sampleFreq)
                         *obs.comm.nbit*(obs.comm.channel_num<<obs.comm.isComplex);
    long read_buffer_bytes=(read_buffer_bits+7)/8+16;
    CHECK_CUDA(cudaMallocHost((void**)&obs.a0.data,read_buffer_bytes));
    CHECK_CUDA(cudaMallocHost((void**)&obs.a1.data,read_buffer_bytes));
    CHECK_CUDA(cudaMallocHost((void**)&raw0_alt,read_buffer_bytes));
    CHECK_CUDA(cudaMallocHost((void**)&raw1_alt,read_buffer_bytes));
    win = make_window(cfg.nfft);
    CHECK_CUDA(cudaStreamCreate(&stream0));
    CHECK_CUDA(cudaStreamCreate(&stream1));
    CHECK_CUDA(cudaStreamCreate(&stream_h2d0));
    CHECK_CUDA(cudaStreamCreate(&stream_h2d1));
    CHECK_CUDA(cudaStreamCreate(&stream_xc));
    CHECK_CUDA(cudaStreamCreate(&stream_ac0));
    CHECK_CUDA(cudaStreamCreate(&stream_ac1));
    CHECK_CUDA(cudaEventCreate(&evt0_ready));
    CHECK_CUDA(cudaEventCreate(&evt1_ready));
    CHECK_CUDA(cudaEventCreate(&evt0_ready_alt));
    CHECK_CUDA(cudaEventCreate(&evt1_ready_alt));
    CHECK_CUDA(cudaEventCreate(&evt_h2d0_done));
    CHECK_CUDA(cudaEventCreate(&evt_h2d1_done));
    CHECK_CUDA(cudaEventCreate(&evt_h2d0_done_alt));
    CHECK_CUDA(cudaEventCreate(&evt_h2d1_done_alt));
    CHECK_CUDA(cudaEventCreate(&evt_xc_done));
    CHECK_CUDA(cudaEventCreate(&evt_ac0_done));
    CHECK_CUDA(cudaEventCreate(&evt_ac1_done));
    CHECK_CUDA(cudaEventCreate(&evt_xc_done_alt));
    CHECK_CUDA(cudaEventCreate(&evt_ac0_done_alt));
    CHECK_CUDA(cudaEventCreate(&evt_ac1_done_alt));
    CHECK_CUDA(cudaMalloc(&d_frac0,fft_num*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_frac1,fft_num*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_delay0,fft_num*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_delay1,fft_num*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_sample0,fft_num*sizeof(long)));
    CHECK_CUDA(cudaMalloc(&d_sample1,fft_num*sizeof(long)));
    CHECK_CUDA(cudaMalloc(&d_frac0_alt,fft_num*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_frac1_alt,fft_num*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_delay0_alt,fft_num*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_delay1_alt,fft_num*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_sample0_alt,fft_num*sizeof(long)));
    CHECK_CUDA(cudaMalloc(&d_sample1_alt,fft_num*sizeof(long)));
    CHECK_CUDA(cudaMalloc(&d_win,cfg.nfft*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_raw0,read_buffer_bytes));
    CHECK_CUDA(cudaMalloc(&d_raw1,read_buffer_bytes));
    CHECK_CUDA(cudaMalloc(&d_raw0_alt,read_buffer_bytes));
    CHECK_CUDA(cudaMalloc(&d_raw1_alt,read_buffer_bytes));
    CHECK_CUDA(cudaMalloc(&d_time0,calc_data_num*sizeof(cufftDoubleComplex)));
    CHECK_CUDA(cudaMalloc(&d_time1,calc_data_num*sizeof(cufftDoubleComplex)));
    CHECK_CUDA(cudaMalloc(&d_time0_alt,calc_data_num*sizeof(cufftDoubleComplex)));
    CHECK_CUDA(cudaMalloc(&d_time1_alt,calc_data_num*sizeof(cufftDoubleComplex)));
    CHECK_CUDA(cudaMalloc(&d_spec_xc,calc_data_num*sizeof(cufftDoubleComplex)));
    CHECK_CUDA(cudaMalloc(&d_spec_ac0,calc_data_num*sizeof(cufftDoubleComplex)));
    CHECK_CUDA(cudaMalloc(&d_spec_ac1,calc_data_num*sizeof(cufftDoubleComplex)));
    CHECK_CUDA(cudaMalloc(&d_spec_xc_alt,calc_data_num*sizeof(cufftDoubleComplex)));
    CHECK_CUDA(cudaMalloc(&d_spec_ac0_alt,calc_data_num*sizeof(cufftDoubleComplex)));
    CHECK_CUDA(cudaMalloc(&d_spec_ac1_alt,calc_data_num*sizeof(cufftDoubleComplex)));
    CHECK_CUDA(cudaMalloc(&d_part_xc,(long)max_sum_partial_num*cfg.nfft*sizeof(cufftDoubleComplex)));
    CHECK_CUDA(cudaMalloc(&d_part_ac0,(long)max_sum_partial_num*cfg.nfft*sizeof(cufftDoubleComplex)));
    CHECK_CUDA(cudaMalloc(&d_part_ac1,(long)max_sum_partial_num*cfg.nfft*sizeof(cufftDoubleComplex)));
    CHECK_CUDA(cudaMalloc(&d_part_xc_alt,(long)max_sum_partial_num*cfg.nfft*sizeof(cufftDoubleComplex)));
    CHECK_CUDA(cudaMalloc(&d_part_ac0_alt,(long)max_sum_partial_num*cfg.nfft*sizeof(cufftDoubleComplex)));
    CHECK_CUDA(cudaMalloc(&d_part_ac1_alt,(long)max_sum_partial_num*cfg.nfft*sizeof(cufftDoubleComplex)));
    CHECK_CUDA(cudaMemcpy(d_win,win.data(),cfg.nfft*sizeof(double),cudaMemcpyHostToDevice));
    ensure_dir_exists(swout.dir);
    
    ////运行
    double program_time_start=now_sec();
    for(i=0;cfg.duration>0;i++){
        swout.name=swout.prefix+"_"+std::to_string(i)+".swin";
        swout.file=checked_fopen(swout.dir+swout.name,batch?"wbx":"wb");

        double duration=(swout.duration<cfg.duration)?swout.duration:cfg.duration;
        printf("##########################################################################################\n");
        printf("group:%d start:%lf duration:%f output:%s\n",i+1,cfg.start_time,duration,swout.name.c_str());

        run_pipeline(cfg.start_time,duration);
        cfg.start_time+=duration;
        cfg.duration-=duration;

        fclose(swout.file);
        std::cout<<swout.name+" generated"<<std::endl;
        printf("remaining %lfs\n",cfg.duration);
    }
    double program_time_end=now_sec();
    printf("程序总耗时：%f，其中读取耗时：%fs\n",program_time_end-program_time_start,full_program_read_time);
    ////反初始化
    cudaFreeHost(obs.a1.data);
    cudaFreeHost(obs.a0.data);
    cudaFreeHost(raw1_alt);
    cudaFreeHost(raw0_alt);
    if(plan1) cufftDestroy(plan1);
    if(plan0) cufftDestroy(plan0);
    cudaStreamDestroy(stream0);
    cudaStreamDestroy(stream1);
    cudaStreamDestroy(stream_xc);
    cudaStreamDestroy(stream_ac0);
    cudaStreamDestroy(stream_ac1);
    cudaStreamDestroy(stream_h2d0);
    cudaStreamDestroy(stream_h2d1);
    cudaEventDestroy(evt0_ready);
    cudaEventDestroy(evt1_ready);
    cudaEventDestroy(evt0_ready_alt);
    cudaEventDestroy(evt1_ready_alt);
    cudaEventDestroy(evt_h2d0_done);
    cudaEventDestroy(evt_h2d1_done);
    cudaEventDestroy(evt_h2d0_done_alt);
    cudaEventDestroy(evt_h2d1_done_alt);
    cudaEventDestroy(evt_xc_done);
    cudaEventDestroy(evt_ac0_done);
    cudaEventDestroy(evt_ac1_done);
    cudaEventDestroy(evt_xc_done_alt);
    cudaEventDestroy(evt_ac0_done_alt);
    cudaEventDestroy(evt_ac1_done_alt);
    cudaFree(d_spec_ac1);
    cudaFree(d_spec_ac0);
    cudaFree(d_spec_xc);
    cudaFree(d_spec_ac1_alt);
    cudaFree(d_spec_ac0_alt);
    cudaFree(d_spec_xc_alt);
    cudaFree(d_part_ac1);
    cudaFree(d_part_ac0);
    cudaFree(d_part_xc);
    cudaFree(d_part_ac1_alt);
    cudaFree(d_part_ac0_alt);
    cudaFree(d_part_xc_alt);
    cudaFree(d_time1);
    cudaFree(d_time0);
    cudaFree(d_time1_alt);
    cudaFree(d_time0_alt);
    cudaFree(d_raw1);
    cudaFree(d_raw0);
    cudaFree(d_raw1_alt);
    cudaFree(d_raw0_alt);
    cudaFree(d_win);
    cudaFree(d_sample1);
    cudaFree(d_sample0);
    cudaFree(d_sample1_alt);
    cudaFree(d_sample0_alt);
    cudaFree(d_delay1);
    cudaFree(d_delay0);
    cudaFree(d_delay1_alt);
    cudaFree(d_delay0_alt);
    cudaFree(d_frac1);
    cudaFree(d_frac0);
    cudaFree(d_frac1_alt);
    cudaFree(d_frac0_alt);
    return 0;
    }
    catch(const std::exception& e){
        fprintf(stderr,"fatal error: %s\n",e.what());
        return 1;
    }
}
