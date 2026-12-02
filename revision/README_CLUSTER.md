# Physical multi-node test (pending)

No network scaling result is supplied. Use at least two physical machines when access becomes available. Do not change hostname strings to make local ranks look distributed.

1. Put the identical package, Python environment and compiled kernel at the same path on each host. Use compatible MPI builds, CPUs and filesystem paths. Run `python3 revision/scripts/test_kernel.py` on each host.
2. Record node model, physical cores allocated, RAM, MPI version, network type/speed, launcher allocation, governor/frequency policy and other jobs. These must be real machine records. The scripts cannot infer the network link's speed reliably.
3. Create a hostfile with actual assigned names and slot counts. Launch a hostname test to confirm rank placement before timing.
4. Run, using the MPI implementation's binding options for your allocation:

```bash
python3 revision/scripts/run_suite.py --hostfile hosts.txt --require-multiple-hosts --output cluster_controlled --sessions 3
python3 revision/scripts/analyze.py --input cluster_controlled --output cluster_analysis
```

The default launcher uses `--bind-to none`; the Python worker then uses disjoint CPU sets within the visible allocation on Linux. Edit allocation/binding deliberately for your cluster and record the exact command. If two ranks land on the same host, the runner stops rather than labeling the test multi-node. Configure rank mapping in the launcher if needed; for Open MPI, a suitable `--map-by` policy depends on available nodes and allocated slots. The hostfile alone does not guarantee the placement.

For strong scaling, hold N,d,Q fixed at P=1,2,4 with one thread per rank. For weak scaling use N=65536*P,d=128,Q=8. The supplementary weak-scaling runner is `scripts/weak_scaling.py`. Repeat the same schedule on the nodes and retain raw JSON. Report initial distribution, construction, broadcast, search, gather/wait, root merge, warm search and launcher wall time separately. Launcher wall time also includes imports, validation and repeated timing windows; it is not one-query end-to-end latency.

The included model was fitted on one Linux host. Refit it with cluster training cases before evaluating cluster holdouts. Do not use test cases to tune model choices.
