/* The chipformer RV32 address map (RAM at 0x100, read-only data at 0x20000, code at 0x40000).
   .cfg comes first in RAM (0x100: the seed word the host writes before a run, like calc_in).
   .persist at 0x5000 holds the learned skill (header + counts); NOLOAD, so a saved RAM block
   carries it to a fresh recall-only program. */
ENTRY(_start)
MEMORY
{
  RAM (rw)  : ORIGIN = 0x100,   LENGTH = 0x4F00
  PERS (rw) : ORIGIN = 0x5000,  LENGTH = 0x1000
  DROM (r)  : ORIGIN = 0x20000, LENGTH = 128K
  ROM (rx)  : ORIGIN = 0x40000, LENGTH = 256K
}
SECTIONS
{
  .text : { *(.text.init) *(.text .text.*) } > ROM
  .rodata : { *(.rodata .rodata.* .srodata .srodata.*) } > DROM
  .cfg : { *(.cfg) } > RAM
  .data : { *(.data .data.* .sdata .sdata.*) } > RAM
  .bss : { *(.bss .bss.* .sbss .sbss.*) *(COMMON) . = ALIGN(16); } > RAM
  .persist (NOLOAD) : { *(.persist) } > PERS
  /DISCARD/ : { *(.comment) *(.riscv.attributes) *(.note*) *(.eh_frame*) }
}
