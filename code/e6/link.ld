/* The chipformer RV32 address map (RAM at 0x100, read-only data at 0x20000, code at 0x40000),
   plus a fixed .persist block at 0x5000 that holds everything the agent learns, so a saved
   machine state carries the skill to a fresh program. NOLOAD: not part of the loaded image. */
ENTRY(_start)
MEMORY
{
  RAM (rw)  : ORIGIN = 0x100,   LENGTH = 0x4F00
  PERS (rw) : ORIGIN = 0x5000,  LENGTH = 0x2000
  DROM (r)  : ORIGIN = 0x20000, LENGTH = 128K
  ROM (rx)  : ORIGIN = 0x40000, LENGTH = 256K
}
SECTIONS
{
  .text : { *(.text.init) *(.text .text.*) } > ROM
  .rodata : { *(.rodata .rodata.* .srodata .srodata.*) } > DROM
  .data : { *(.data .data.* .sdata .sdata.*) } > RAM
  .bss : { *(.bss .bss.* .sbss .sbss.*) *(COMMON) . = ALIGN(16); } > RAM
  .persist (NOLOAD) : { *(.persist) } > PERS
  /DISCARD/ : { *(.comment) *(.riscv.attributes) *(.note*) *(.eh_frame*) }
}
