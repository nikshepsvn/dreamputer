/* QwenPU's RV32 address map (env/rom.ld: RAM at 0x100, read-only data at 0x20000, code at
   0x40000) plus two fixed skill blocks: the active skill at 0x3000 and the host's staging slot
   at 0x4400 (4,840 bytes each), and 256 bytes at 0x5800 reserved for E5's skill readout.
   NOLOAD: zero in a fresh snapshot. Stack: 0x5900..0x8000. */
ENTRY(_start)
MEMORY
{
  RAM (rw)   : ORIGIN = 0x100,   LENGTH = 0x2F00
  SKILL (rw) : ORIGIN = 0x3000,  LENGTH = 0x1400
  STAGE (rw) : ORIGIN = 0x4400,  LENGTH = 0x1400
  RDOUT (rw) : ORIGIN = 0x5800,  LENGTH = 0x100
  DROM (r)   : ORIGIN = 0x20000, LENGTH = 128K
  ROM (rx)   : ORIGIN = 0x40000, LENGTH = 256K
}
SECTIONS
{
  .text : { *(.text.init) *(.text .text.*) } > ROM
  .rodata : { *(.rodata .rodata.* .srodata .srodata.*) } > DROM
  .data : { *(.data .data.* .sdata .sdata.*) } > RAM
  .bss : { *(.bss .bss.* .sbss .sbss.*) *(COMMON) . = ALIGN(16); } > RAM
  .skill (NOLOAD) : { *(.skill) } > SKILL
  .stage (NOLOAD) : { *(.stage) } > STAGE
  .readout (NOLOAD) : { *(.readout) } > RDOUT
  /DISCARD/ : { *(.comment) *(.riscv.attributes) *(.note*) *(.eh_frame*) }
}
