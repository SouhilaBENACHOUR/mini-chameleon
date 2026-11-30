# usage: bash scripts/scaling_lu.sh "<versions>" "<sizes>" "<threads>" [build_dir] [tile_size]
# strong scaling of dgetrf: median of 5 single-call runs, threads pinned on cores 0..t-1
# omp: OPENBLAS_NUM_THREADS=1 (cblas_dtrsm must stay sequential); vendor: OPENBLAS_NUM_THREADS=t
VERSIONS=${1:-"seq omp vendor"}
SIZES=${2:-"1000 2000 4000"}
THREADS=${3:-"1 2 4 8 12 24"}
BUILD=${4:-build/readme}
TILE=${5:-96}
med() { sort -g | awk '{a[NR]=$1} END{print a[int((NR+1)/2)]}'; }
echo "version,threads,size,median_gflops"
for n in $SIZES; do
  for v in $VERSIONS; do
    for t in $THREADS; do
      [ $v = seq ] && [ $t != 1 ] && continue
      ob=1; [ $v = vendor ] && ob=$t
      extra=""; [ $v = omp-t ] && extra="-b $TILE"
      g=$(for k in 1 2 3 4 5; do
            OMP_NUM_THREADS=$t OPENBLAS_NUM_THREADS=$ob taskset -c 0-$((t-1)) $BUILD/testings/perf_dgetrf -v $v -M $n -N $n $extra -i 1 | grep -oE '[0-9.]+e[+-][0-9]+ GFlop/s' | awk '{print $1}'
          done | med)
      echo "$v,$t,$n,$g"
    done
  done
done
