# Your next steps on the Mac

The revised paper includes new Linux experiments. It does not claim that you ran those on your M4. Your three old Mac sessions used different power sources. This is the Mac work Dr. Al-Mamun still needs.

## 1. Extract the new ZIP

Put the extracted `HOC_Final_Project` folder on your Desktop. Keep your old project folder as a backup. Open Terminal. Run one line at a time:

```bash
cd "$HOME/Desktop/HOC_Final_Project"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate hoc-openmp
export SDKROOT="/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk"
export CXX="$CONDA_PREFIX/bin/arm64-apple-darwin20.0.0-clang++"
python3 revision/scripts/mac_controlled.py --prepare
```

This uses your working Conda compiler and Conda Make. It does not call Apple's `make`, `xcrun`, Xcode, or `sudo`. Expected last test line: `PASS: 63 method/case/thread exact top-10 checks`.

## 2. Run three sessions on AC power

Connect the charger. Keep the same power mode for every session. Close heavy applications. Use the same room and table; do not run another benchmark. Let the Mac sit idle for 10 minutes before each session. The script will ask you to type `READY`.

Run the first command and wait for it to finish:

```bash
python3 revision/scripts/mac_controlled.py --session 1
```

Let the Mac idle again, then run:

```bash
python3 revision/scripts/mac_controlled.py --session 2
```

Let it idle again, then run:

```bash
python3 revision/scripts/mac_controlled.py --session 3
```

The script checks AC power and unchanged power settings about every 10 seconds. It also records thermal status when macOS exposes it. This is not a temperature-control system. If AC power is lost, the session is marked invalid. Keep the invalid files and ask for help; do not relabel them PASS.

## 3. Export the results

```bash
python3 revision/scripts/mac_controlled.py --finish
```

Upload `Mac_Controlled_Results_Return.zip`. It contains the new raw results, analysis, power checks, compiler flags, and source. The report can then be updated with those real Mac measurements. It is not updated automatically by this script.

## Optional: run the new adaptive experiments on your Mac

The original rerun above needs only the tools you already used. The new MPI/selector suite additionally needs NumPy, SciPy, Matplotlib, mpi4py, an MPI runtime, and Faiss. Use a user-space Conda environment only if school policy permits; no administrator access is required by the scripts. Do not use the supplied Linux model for M4 performance claims. Recalibrate on M4 first.

```bash
conda install -n hoc-openmp -c conda-forge numpy scipy matplotlib mpi4py openmpi faiss-cpu
python3 revision/scripts/build.py
python3 revision/scripts/test_kernel.py
python3 revision/scripts/run_suite.py --quick --sessions 1 --output mac_smoke
```

The Linux suite uses a four-worker budget. It does not exercise all ten M4 cores. A new three-session Mac adaptive run should use the same AC/idle protocol and keep its output separate. Do not install anything if your school prohibits it. The controlled Part 2 rerun can proceed independently.

## What cannot be completed on one Mac

Several MPI processes on one Mac are still one physical computer. Dr. Al-Mamun's two-node test needs another physical computer or remote cluster access. The package includes the test runner, but no multi-node result is claimed. CUDA is not implemented.
