MODULE=mashf90
# If you add any further potential module files, add them to the next line (must appear later than pes.o)
OBJ=types.o maths.o pes.o linvib.o frexc.o tchybrid.o tully.o mash.o qudvib.o tc_lindblad.o

COMPILER=gfortran
FCOMPILER=gnu95
LIBS=-llapack -lblas
PYTHON ?= python
# Python 3.9 / NumPy 1.26 compatibility in the existing mash environment.
F2PY_CMD=SETUPTOOLS_USE_DISTUTILS=stdlib $(PYTHON) -m numpy.f2py

# Choose between debug (tells which line the code breaks on) and fast (parallel and optimized)
debug: FC=$(COMPILER) -g -fPIC -Wall -Wextra -Wconversion -pedantic --check=all
debug: F2PY=$(F2PY_CMD) --fcompiler=$(FCOMPILER)
debug: main

fast: FLAGS=-O2 -fopenmp -fPIC
fast: FC=$(COMPILER) $(FLAGS)
fast: F2PY=$(F2PY_CMD) --fcompiler=$(FCOMPILER) --f90flags='$(FLAGS)' -lgomp --quiet
fast: main

main: $(MODULE).so

$(MODULE).so: $(OBJ) f2py.f90
	$(F2PY) -c -m $(MODULE) $^ $(LIBS)

%.o: %.f90
	$(FC) -c $^

%.o: %.f
	$(FC) -c $^

tc_lindblad.o: tc_lindblad.f90 types.o pes.o mash.o
	$(FC) -c $<

clean:
	rm -f -r *.o *.so *.mod
