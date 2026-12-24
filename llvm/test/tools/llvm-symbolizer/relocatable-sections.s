# REQUIRES: x86-registered-target

## Addresses in a relocatable object are only unique within a section. Check that
## an address does not get the compile unit or the function name of the same offset
## in another section.

# RUN: llvm-mc -filetype=obj -triple=x86_64 %s -o %t.o
# RUN: llvm-symbolizer --obj=%t.o --functions=short 0x0 0x4 0x8 0x10 \
# RUN:   | FileCheck %s --check-prefixes=CHECK,INLINES
# RUN: llvm-symbolizer --obj=%t.o --functions=short --no-inlines \
# RUN:   0x0 0x4 0x8 0x10 \
# RUN:   | FileCheck %s

## llvm-symbolizer takes the first section that contains the address. For 0x0 that
## is .text.other, which is in the second unit.
#      CHECK:other
# CHECK-NEXT:t.c:4:0
# CHECK-EMPTY:
## For 0x4 it is .text.first.
# CHECK-NEXT:first
# CHECK-NEXT:t.c:1:0
# CHECK-EMPTY:
## For 0x8 it is .text.nodebug, which has no debug info.
# CHECK-NEXT:??
# CHECK-NEXT:??:0:0
# CHECK-EMPTY:
## For 0x10 it is .text.second.
# CHECK-NEXT:inlined
# CHECK-NEXT:t.c:2:0
# INLINES-NEXT:second
# INLINES-NEXT:t.c:3:0
# CHECK-EMPTY:

	.file	1 "t.c"

	.section	.text.other,"ax",@progbits
.Lother_begin:
	.loc	1 4
	.rept	0x4
	nop
	.endr
.Lother_end:

	.section	.text.first,"ax",@progbits
.Lfirst_begin:
	.loc	1 1
	.rept	0x8
	nop
	.endr
.Lfirst_end:

	.section	.text.nodebug,"ax",@progbits
	.zero	0x10

	.section	.text.second,"ax",@progbits
.Lsecond_begin:
	.loc	1 2
	.rept	0x18
	nop
	.endr
.Lsecond_end:

	.section	.debug_abbrev,"",@progbits
	.byte	1                       # Abbreviation Code
	.byte	17                      # DW_TAG_compile_unit
	.byte	1                       # DW_CHILDREN_yes
	.byte	16                      # DW_AT_stmt_list
	.byte	23                      # DW_FORM_sec_offset
	.byte	17                      # DW_AT_low_pc
	.byte	1                       # DW_FORM_addr
	.byte	85                      # DW_AT_ranges
	.byte	23                      # DW_FORM_sec_offset
	.byte	0                       # EOM(1)
	.byte	0                       # EOM(2)
	.byte	2                       # Abbreviation Code
	.byte	46                      # DW_TAG_subprogram
	.byte	0                       # DW_CHILDREN_no
	.byte	3                       # DW_AT_name
	.byte	8                       # DW_FORM_string
	.byte	17                      # DW_AT_low_pc
	.byte	1                       # DW_FORM_addr
	.byte	18                      # DW_AT_high_pc
	.byte	6                       # DW_FORM_data4
	.byte	0                       # EOM(1)
	.byte	0                       # EOM(2)
	.byte	3                       # Abbreviation Code
	.byte	46                      # DW_TAG_subprogram
	.byte	0                       # DW_CHILDREN_no
	.byte	3                       # DW_AT_name
	.byte	8                       # DW_FORM_string
	.byte	32                      # DW_AT_inline
	.byte	11                      # DW_FORM_data1
	.byte	0                       # EOM(1)
	.byte	0                       # EOM(2)
	.byte	4                       # Abbreviation Code
	.byte	46                      # DW_TAG_subprogram
	.byte	1                       # DW_CHILDREN_yes
	.byte	3                       # DW_AT_name
	.byte	8                       # DW_FORM_string
	.byte	17                      # DW_AT_low_pc
	.byte	1                       # DW_FORM_addr
	.byte	18                      # DW_AT_high_pc
	.byte	6                       # DW_FORM_data4
	.byte	0                       # EOM(1)
	.byte	0                       # EOM(2)
	.byte	5                       # Abbreviation Code
	.byte	29                      # DW_TAG_inlined_subroutine
	.byte	0                       # DW_CHILDREN_no
	.byte	49                      # DW_AT_abstract_origin
	.byte	19                      # DW_FORM_ref4
	.byte	17                      # DW_AT_low_pc
	.byte	1                       # DW_FORM_addr
	.byte	18                      # DW_AT_high_pc
	.byte	6                       # DW_FORM_data4
	.byte	88                      # DW_AT_call_file
	.byte	11                      # DW_FORM_data1
	.byte	89                      # DW_AT_call_line
	.byte	11                      # DW_FORM_data1
	.byte	0                       # EOM(1)
	.byte	0                       # EOM(2)
	.byte	6                       # Abbreviation Code
	.byte	17                      # DW_TAG_compile_unit
	.byte	1                       # DW_CHILDREN_yes
	.byte	16                      # DW_AT_stmt_list
	.byte	23                      # DW_FORM_sec_offset
	.byte	17                      # DW_AT_low_pc
	.byte	1                       # DW_FORM_addr
	.byte	18                      # DW_AT_high_pc
	.byte	6                       # DW_FORM_data4
	.byte	0                       # EOM(1)
	.byte	0                       # EOM(2)
	.byte	0                       # EOM(3)

	.section	.debug_info,"",@progbits
.Lcu_begin:
	.long	.Lcu_end-.Lcu_version   # Length of Unit
.Lcu_version:
	.short	4                       # DWARF version number
	.long	.debug_abbrev           # Offset Into Abbrev. Section
	.byte	8                       # Address Size (in bytes)
	.byte	1                       # Abbrev [1] DW_TAG_compile_unit
	.long	.Lline_table            # DW_AT_stmt_list
	.quad	0                       # DW_AT_low_pc
	.long	.Lranges                # DW_AT_ranges
	.byte	2                       # Abbrev [2] DW_TAG_subprogram
	.asciz	"first"                 # DW_AT_name
	.quad	.Lfirst_begin           # DW_AT_low_pc
	.long	.Lfirst_end-.Lfirst_begin # DW_AT_high_pc
.Linlined:
	.byte	3                       # Abbrev [3] DW_TAG_subprogram
	.asciz	"inlined"               # DW_AT_name
	.byte	1                       # DW_AT_inline
	.byte	4                       # Abbrev [4] DW_TAG_subprogram
	.asciz	"second"                # DW_AT_name
	.quad	.Lsecond_begin          # DW_AT_low_pc
	.long	.Lsecond_end-.Lsecond_begin # DW_AT_high_pc
	.byte	5                       # Abbrev [5] DW_TAG_inlined_subroutine
	.long	.Linlined-.Lcu_begin    # DW_AT_abstract_origin
	.quad	.Lsecond_begin          # DW_AT_low_pc
	.long	.Lsecond_end-.Lsecond_begin # DW_AT_high_pc
	.byte	1                       # DW_AT_call_file
	.byte	3                       # DW_AT_call_line
	.byte	0                       # End Of Children Mark
	.byte	0                       # End Of Children Mark
.Lcu_end:

	.long	.Lother_cu_end-.Lother_cu_version # Length of Unit
.Lother_cu_version:
	.short	4                       # DWARF version number
	.long	.debug_abbrev           # Offset Into Abbrev. Section
	.byte	8                       # Address Size (in bytes)
	.byte	6                       # Abbrev [6] DW_TAG_compile_unit
	.long	.Lline_table            # DW_AT_stmt_list
	.quad	.Lother_begin           # DW_AT_low_pc
	.long	.Lother_end-.Lother_begin # DW_AT_high_pc
	.byte	2                       # Abbrev [2] DW_TAG_subprogram
	.asciz	"other"                 # DW_AT_name
	.quad	.Lother_begin           # DW_AT_low_pc
	.long	.Lother_end-.Lother_begin # DW_AT_high_pc
	.byte	0                       # End Of Children Mark
.Lother_cu_end:

	.section	.debug_ranges,"",@progbits
.Lranges:
	.quad	.Lfirst_begin
	.quad	.Lfirst_end
	.quad	.Lsecond_begin
	.quad	.Lsecond_end
	.quad	0
	.quad	0

	.section	.debug_line,"",@progbits
.Lline_table:
