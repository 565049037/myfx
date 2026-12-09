# myfx

A two-station CUDA FX correlator for VDIF baseband recordings. It reads single or numbered station files, applies delay and fringe corrections, computes spectra and accumulates the cross- and autocorrelations into SWIN files.

## Build

Use Linux with a C++17-capable CUDA host compiler, GNU Make, the CUDA Toolkit with cuFFT, and the [DiFX vdifio library](https://difxdoc.readthedocs.io/en/latest/sources/difx_programs.html). Install vdifio's headers and shared library before building.

```sh
make
```

If needed, point `NVCC` to the toolkit compiler and set `VDIFIO_CPPFLAGS` and `VDIFIO_LDLIBS` to your vdifio include and linker flags. The executable is `build/myfx_gpu`. Use `make clean` before rebuilding with different flags.

## Configure and run

```sh
cp input.example input.local
./build/myfx_gpu --check-config input.local
./build/myfx_gpu --batch input.local
```

Fill the local file before running the commands. The configuration accepts one `key = value` per line and full-line comments beginning with `#`. The program also reads the original UTF-8 `$myfx` section format. Paths are resolved relative to the working directory unless they are absolute. Keep the filled configuration and recordings outside the repository or in ignored local paths.

| Settings | Meaning |
| --- | --- |
| `station_a_directory`, `station_b_directory` | Location of each station's recording files |
| `station_a_filename`, `station_b_filename` | Optional filename within each station's directory. When set, it selects a single input file for that station. |
| `station_a_pattern`, `station_b_pattern` | Two space-separated tokens giving the prefix and suffix around the integer file index. Double-quote a token with spaces and use `""` for an empty token. Both stations should provide files for the same indices. |
| `station_a_channels`, `station_b_channels` | Space-separated, zero-based channel indices in pairing order. Use the same number of indices for each station. |
| `file_numbers`, `time_range_s` | Inclusive start/end indices for numbered input and the processing interval in seconds relative to the reference epoch |
| `reference_mjd`, `reference_second` | Optional reference epoch as an MJD day and seconds from its start. Set both together. If omitted, the correlator uses the later of the two station start times. |
| `sample_rate_mhz`, `center_frequency_ghz`, `fft_size` | Sample rate, center frequency and FFT size |
| `integration_s`, `chunk_s`, `output_file_duration_s` | Integration duration, maximum duration processed per batch and maximum duration per output file, all in seconds |
| `window`, `quantization_correction` | Optional Boolean flags. Both default to false. When correction is enabled, supply the directory containing the correction matrices in `quantization_directory`. |
| `station_*_delay_model` | Optional delay-polynomial coefficients in ascending order, with up to six coefficients per station. Omitted coefficients are zero. |
| `station_*_delay_offset_s`, `station_*_delay_rate_ps_per_s` | Optional offsets in seconds and ps/s. Their defaults are zero. The offsets are subtracted from the constant and first-order delay terms respectively. |
| `output_directory`, `output_prefix` | Destination directory and filename prefix for the generated SWIN files |

For optional quantization correction, supply the five matrices `myfx_xc_gain.csv`, `myfx_ac0_gain.csv`, `myfx_ac1_gain.csv`, `myfx_ac0_offset.csv` and `myfx_ac1_offset.csv`. Each contains `channel_pairs × fft_size` numeric values in channel-major order.

Use `--check-config` to validate settings before opening recordings or allocating GPU buffers. Use `--batch` for unattended execution. It rejects existing output files. Running with a positional configuration path and without an option displays a preview and prompts for confirmation. The bare command looks for a local `input.txt`.

To scan a delay-rate offset, set `station_a_delay_rate_ps_per_s` to the desired value in your local configuration before each run and choose a distinct output directory or prefix for each result.

## Delay-model helper

`tools/delay_model.py` contains the separate CALC11 coefficient helpers. The correlator receives its delay coefficients through the configuration. The helper expects NumPy, Astropy and a compatible [pycalc11](https://github.com/aelanman/pycalc11) installation. The helper loads pycalc11 when a model function is called. Use an installation with a working DE421 ephemeris setup. Supply the observation epoch and coordinates when calling its functions.

## License

Copyright (c) 2026 HUANG Qiu-yu.

This project is licensed under the GNU General Public License, version 3 or any later version (`GPL-3.0-or-later`). See [LICENSE](LICENSE).

Install DiFX vdifio, the NVIDIA CUDA Toolkit and pycalc11 separately under their respective licenses.
