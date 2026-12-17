# The warehouse on AWS

Many halls on rented machines: the same seeds must say the same digests
as on this machine, whatever the processor, and a sweep of a million
seeds says how often a hall gets stuck. One hall is far too small to be
split over machines (1,000 robots step some 77,000 frames a second on a
laptop); what a cluster is for here is more halls, each its own seed.

Every launch costs money and is the account owner's to start. What has
been run is in the main README (On other machines).

## What is run

| | what | machine | about |
|---|---|---|---|
| 1 | The same digests: 100,000 robots for 1,000 frames on one thread, on all, on a GPU; seeds 1 to 3,000 of the sweep | `x86`, `arm`, `gpu`, one after the other | some minutes each (`x86` done) |
| 2 | 100,000 seeds: how long a seed takes there | `x86` | half an hour (done: 53 seeds a second) |
| 3 | A million seeds | `x86` or `arm` | five to six hours |
| 4 | Halls a second on 1, 2 and 4 machines | 4 x c7a.4xlarge | an hour (scripts not written yet) |
| 5 | The seeds that got stuck, under the policies | `x86` | an hour (not written yet) |

All within 64 vCPUs at a time (one 16xlarge, or four 4xlarge). Setup
on `x86` took a few minutes, steps 1 and 2 together 50 minutes of the
instance, about $3; the other times are guesses from that.

The sweep is `check/sweep.py` with 1,000 robots, 20,000 frames and
rings of up to 44 (the limit that makes a hall get stuck now and then,
see the main README). `laptop.txt` is this machine's seeds 1 to 3,000,
a line a seed: `seed digest stuck first`.

## From this machine

```sh
aws/preflight.sh                  # who, quotas, prices, what is running; starts nothing
aws/launch.sh x86                 # starts it, writes aws/instance-x86.txt
aws/push.sh x86                   # sources (main's last commit), toolchain lock, setup.sh;
                                  # prints the line that starts setup and step 1 there
# ... setup about half an hour, step 1 some minutes: ssh in, tail -f setup.log run.log
aws/fetch.sh x86                  # into build/warehouse/aws/x86/
aws/compare.py x86                # every digest against laptop.txt
# steps 2 and 3, on the instance (a sweep started again goes on where it was):
#   nohup sh Work/ent-lang/examples/warehouse/aws/run.sh sweep 3001 100000 > sweep.log 2>&1 &
aws/fetch.sh x86
aws/summary.py ../../../build/warehouse/aws/x86/seeds-*.txt
aws/teardown.sh x86               # fetches once more and terminates
```

`KEY` names the key pair to use (`ent-warehouse` where nothing is said,
made at the first launch), `REGION` the region, `TYPE` another instance
type, `HOURS` after how many the instance shuts itself down (10).
`gpu` is the Deep Learning Base image with CUDA; it needs the G quota
(8 vCPUs for g5.2xlarge).
