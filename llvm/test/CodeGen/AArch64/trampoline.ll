; RUN: llc -mtriple=aarch64-linux-gnu < %s | FileCheck %s --check-prefixes=CHECK-LINUX
; RUN: llc -mtriple=aarch64-none-eabi < %s | FileCheck %s --check-prefixes=CHECK-LINUX
; RUN: llc -mtriple=aarch64-pc-windows-msvc < %s | FileCheck %s --check-prefix=CHECK-PC
; RUN: llc -mtriple=aarch64-pc-windows-msvc -filetype=obj %s -o %t.obj
; RUN: llc -mtriple=aarch64-apple-darwin < %s | FileCheck %s --check-prefixes=CHECK-APPLE

@trampg = internal global [36 x i8] zeroinitializer, align 8

declare void @llvm.init.trampoline(i8*, i8*, i8*);
declare i8* @llvm.adjust.trampoline(i8*);

define i8* @f(i8* nest %x, i64 %y) {
; CHECK-LINUX-LABEL: f:
; CHECK-LINUX:       add x0, x15, x0
; CHECK-LINUX:       ret
;
; CHECK-PC-LABEL: f:
; CHECK-PC:       .seh_proc f
; CHECK-PC:       mov x9, x15
; CHECK-PC-NEXT:  .seh_nop
; CHECK-PC:       bl __chkstk
; CHECK-PC-NEXT:  .seh_nop
; CHECK-PC:       sub sp, sp, x15, lsl #4
; CHECK-PC-NEXT:  .seh_stackalloc 974016
; CHECK-PC-NEXT:  mov x15, x9
; CHECK-PC-NEXT:  .seh_nop
; CHECK-PC-NEXT:  .seh_endprologue
; CHECK-PC-NEXT:  add x0, x15, x0
; CHECK-PC:       ret
;
; CHECK-APPLE-LABEL: f:
; CHECK-APPLE:       add x0, x15, x0
; CHECK-APPLE:       ret
  %chkstack = alloca [974010 x i8]
  %sum = getelementptr i8, i8* %x, i64 %y
  ret i8* %sum
}

define i64 @func1() {
; CHECK-LINUX-LABEL: func1:
; CHECK-LINUX-DAG:   mov w{{[0-9]+}}, #544
; CHECK-LINUX-DAG:   movk w{{[0-9]+}}, #54815, lsl #16
; CHECK-LINUX-DAG:   mov x{{[0-9]+}}, #143
; CHECK-LINUX-DAG:   movk x{{[0-9]+}}, #22528, lsl #16
; CHECK-LINUX-DAG:   movk x{{[0-9]+}}, #177, lsl #32
; CHECK-LINUX-DAG:   movk x{{[0-9]+}}, #22528, lsl #48
; CHECK-LINUX:       bl __clear_cache
; CHECK-LINUX:       ret
;
; CHECK-PC-LABEL: func1:
; CHECK-PC-DAG:      mov w{{[0-9]+}}, #544
; CHECK-PC-DAG:      movk w{{[0-9]+}}, #54815, lsl #16
; CHECK-PC-DAG:      mov x{{[0-9]+}}, #143
; CHECK-PC-DAG:      movk x{{[0-9]+}}, #22528, lsl #16
; CHECK-PC-DAG:      movk x{{[0-9]+}}, #177, lsl #32
; CHECK-PC-DAG:      movk x{{[0-9]+}}, #22528, lsl #48
; CHECK-PC:          bl __clear_cache
; CHECK-PC:          ret
;
; CHECK-APPLE-LABEL: func1:
; CHECK-APPLE-DAG:   mov w{{[0-9]+}}, #544
; CHECK-APPLE-DAG:   movk w{{[0-9]+}}, #54815, lsl #16
; CHECK-APPLE-DAG:   mov x{{[0-9]+}}, #143
; CHECK-APPLE-DAG:   movk x{{[0-9]+}}, #22528, lsl #16
; CHECK-APPLE-DAG:   movk x{{[0-9]+}}, #177, lsl #32
; CHECK-APPLE-DAG:   movk x{{[0-9]+}}, #22528, lsl #48
; CHECK-APPLE:       bl ___clear_cache
; CHECK-APPLE:       ret
  %val = alloca i64
  %val8 = bitcast i64* %val to i8*
  %tramp = alloca [36 x i8], align 8
  %tramp8 = getelementptr inbounds [36 x i8], [36 x i8]* %tramp, i64 0, i64 0
  call void @llvm.init.trampoline(i8* %tramp8, i8* bitcast (i8* (i8*, i64)* @f to i8*), i8* %val8)
  %fp = call i8* @llvm.adjust.trampoline(i8* %tramp8)
  ret i64 0
}

define i64 @func2() {
; CHECK-LINUX-LABEL: func2:
; CHECK-LINUX:       mov x{{[0-9]+}}, #143
; CHECK-LINUX:       bl __clear_cache
; CHECK-LINUX:       ret
;
; CHECK-PC-LABEL: func2:
; CHECK-PC:       mov x{{[0-9]+}}, #143
; CHECK-PC:       bl __clear_cache
; CHECK-PC:       ret
;
; CHECK-APPLE-LABEL: func2:
; CHECK-APPLE:       mov x{{[0-9]+}}, #143
; CHECK-APPLE:       bl ___clear_cache
; CHECK-APPLE:       ret
  %val = alloca i64
  %val8 = bitcast i64* %val to i8*
  call void @llvm.init.trampoline(i8* getelementptr inbounds ([36 x i8], [36 x i8]* @trampg, i64 0, i64 0), i8* bitcast (i8* (i8*, i64)* @f to i8*), i8* %val8)
  %fp = call i8* @llvm.adjust.trampoline(i8* getelementptr inbounds ([36 x i8], [36 x i8]* @trampg, i64 0, i64 0))
  ret i64 0
}
