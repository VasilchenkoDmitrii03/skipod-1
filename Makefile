# Сборка на Polus: OpenMP через xlc_r, MPI и гибрид через mpixlc
# (среда Spectrum MPI подключается перед сборкой: . /polusfs/setenv/setup.SMPI)

all: prog_omp prog_mpi prog_hybrid

prog_omp: poisson_omp.c problem.h
	xlc_r -O1 -qsmp=omp -qarch=pwr8 poisson_omp.c -o prog_omp -lm

prog_mpi: poisson_mpi.c problem.h
	. /polusfs/setenv/setup.SMPI && mpixlc -O1 -qarch=pwr8 poisson_mpi.c -o prog_mpi -lm

prog_hybrid: poisson_mpi.c problem.h
	. /polusfs/setenv/setup.SMPI && mpixlc -O1 -qsmp=omp -qarch=pwr8 poisson_mpi.c -o prog_hybrid -lm

upload:
	scp poisson_omp.c poisson_mpi.c problem.h Makefile omp_*.lsf mpi_*.lsf hybrid_*.lsf polus:~/skmodel/

# Локальная проверка последовательной версии (gcc, без Polus)
local:
	gcc -O1 -Wno-unknown-pragmas poisson_omp.c -o prog -lm
	./prog 20 20
	./prog 40 40
	./prog 80 80

# --- OpenMP ---
run_omp400:
	bsub < omp_1_400x600.lsf
	bsub < omp_2_400x600.lsf
	bsub < omp_4_400x600.lsf
	bsub < omp_8_400x600.lsf
	bsub < omp_16_400x600.lsf

run_omp800:
	bsub < omp_1_800x1200.lsf
	bsub < omp_4_800x1200.lsf
	bsub < omp_8_800x1200.lsf
	bsub < omp_16_800x1200.lsf
	bsub < omp_32_800x1200.lsf

# --- MPI ---
run_mpi400:
	bsub < mpi_2_400x600.lsf
	bsub < mpi_4_400x600.lsf
	bsub < mpi_8_400x600.lsf
	bsub < mpi_16_400x600.lsf

run_mpi800:
	bsub < mpi_4_800x1200.lsf
	bsub < mpi_8_800x1200.lsf
	bsub < mpi_16_800x1200.lsf
	bsub < mpi_32_800x1200.lsf

# --- Гибрид MPI+OpenMP ---
run_hybrid400:
	bsub < hybrid_2x1_400x600.lsf
	bsub < hybrid_2x2_400x600.lsf
	bsub < hybrid_2x4_400x600.lsf
	bsub < hybrid_2x8_400x600.lsf

run_hybrid800:
	bsub < hybrid_4x1_800x1200.lsf
	bsub < hybrid_4x2_800x1200.lsf
	bsub < hybrid_4x4_800x1200.lsf
	bsub < hybrid_4x8_800x1200.lsf

results:
	grep -h "^M=" omp_*.out mpi_*.out hybrid_*.out 2>/dev/null | sort

clean:
	rm -f *.out *.err

.PHONY: all upload local run_omp400 run_omp800 run_mpi400 run_mpi800 \
        run_hybrid400 run_hybrid800 results clean
