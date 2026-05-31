; RUN: opt < %s -passes='simplifycfg<sink-common-insts>' -S | FileCheck %s

; When both sunk stores carry !invariant.group, every path already asserted the
; invariant, so the sunk store may keep !invariant.group.
define void @sink_keeps_invariant_group_when_both(i1 %cond, i32* %p, i32 %a, i32 %b) {
; CHECK-LABEL: define void @sink_keeps_invariant_group_when_both(
; CHECK-NEXT:  entry:
; CHECK-NEXT:    [[V:%.*]] = select i1 %cond, i32 %a, i32 %b
; CHECK-NEXT:    store i32 [[V]], i32* %p, align 4, !invariant.group [[META0:![0-9]+]]
; CHECK-NEXT:    ret void
entry:
  br i1 %cond, label %then, label %else
then:
  store i32 %a, i32* %p, align 4, !invariant.group !0
  br label %end
else:
  store i32 %b, i32* %p, align 4, !invariant.group !0
  br label %end
end:
  ret void
}

; When only one of the sunk stores carries !invariant.group (either K or J in
; combineMetadataForCSE), keeping it would assert the invariant on the other
; path, which never promised it. The sunk store must drop !invariant.group.
define void @sink_drops_invariant_group_when_then_only(i1 %cond, i32* %p, i32 %a, i32 %b) {
; CHECK-LABEL: define void @sink_drops_invariant_group_when_then_only(
; CHECK-NEXT:  entry:
; CHECK-NEXT:    [[V:%.*]] = select i1 %cond, i32 %a, i32 %b
; CHECK-NEXT:    store i32 [[V]], i32* %p, align 4{{$}}
; CHECK-NEXT:    ret void
entry:
  br i1 %cond, label %then, label %else
then:
  store i32 %a, i32* %p, align 4, !invariant.group !0
  br label %end
else:
  store i32 %b, i32* %p, align 4
  br label %end
end:
  ret void
}

define void @sink_drops_invariant_group_when_else_only(i1 %cond, i32* %p, i32 %a, i32 %b) {
; CHECK-LABEL: define void @sink_drops_invariant_group_when_else_only(
; CHECK-NEXT:  entry:
; CHECK-NEXT:    [[V:%.*]] = select i1 %cond, i32 %a, i32 %b
; CHECK-NEXT:    store i32 [[V]], i32* %p, align 4{{$}}
; CHECK-NEXT:    ret void
entry:
  br i1 %cond, label %then, label %else
then:
  store i32 %a, i32* %p, align 4
  br label %end
else:
  store i32 %b, i32* %p, align 4, !invariant.group !0
  br label %end
end:
  ret void
}

!0 = !{}
; CHECK: [[META0]] = !{}
