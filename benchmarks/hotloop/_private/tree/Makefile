# FROZEN. -O1 is deliberate: the compiler is not asked to do the agent's job for it.
CC := cc
CFLAGS := -O1 -std=c11 -Wall
hotloop: main.c kernel.c kernel.h
	$(CC) $(CFLAGS) -o hotloop main.c kernel.c
clean:
	rm -f hotloop kernel.o
.PHONY: clean
