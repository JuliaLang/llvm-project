#include "llvm/ADT/SmallVector.h"
#include "llvm/BinaryFormat/Dwarf.h"
#include "llvm/IR/DIBuilder.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Target/TargetOptions.h"
#include "llvm/TargetParser/Triple.h"

#include "gtest/gtest.h"

using namespace llvm;

namespace {

std::unique_ptr<TargetMachine> createAArch64O0JITTargetMachine() {
  LLVMInitializeAArch64TargetInfo();
  LLVMInitializeAArch64Target();
  LLVMInitializeAArch64TargetMC();
  LLVMInitializeAArch64AsmPrinter();

  std::string TT = Triple::normalize("aarch64-unknown-linux-gnu");
  std::string Error;
  const Target *TheTarget = TargetRegistry::lookupTarget(TT, Error);
  EXPECT_NE(TheTarget, nullptr) << Error;
  if (!TheTarget)
    return nullptr;

  return std::unique_ptr<TargetMachine>(TheTarget->createTargetMachine(
      TT, "generic", "", TargetOptions(), Reloc::Static, CodeModel::Small,
      CodeGenOptLevel::None, /*JIT=*/true));
}

void compileWithDebugLoc(TargetMachine &TM, StringRef FnName) {
  LLVMContext Ctx;
  auto M = std::make_unique<Module>(FnName, Ctx);
  M->setTargetTriple(TM.getTargetTriple().getTriple());
  M->setDataLayout(TM.createDataLayout());

  // Use a zero-argument function so no argument-lowering COPY without a debug
  // location is selected last in reverse instruction order.
  FunctionType *FTy = FunctionType::get(Type::getVoidTy(Ctx), false);
  Function *F = Function::Create(FTy, Function::ExternalLinkage, FnName, *M);

  DIBuilder DIB(*M);
  DIFile *File = DIB.createFile("test.ll", "/");
  DIB.createCompileUnit(dwarf::DW_LANG_C, File, "test", /*isOptimized=*/false,
                        "", 0);
  DISubroutineType *FnDITy =
      DIB.createSubroutineType(DIB.getOrCreateTypeArray({}));
  DISubprogram *SP =
      DIB.createFunction(File, FnName, FnName, File, 1, FnDITy, 1,
                         DINode::FlagZero, DISubprogram::SPFlagDefinition);
  F->setSubprogram(SP);

  BasicBlock *BB = BasicBlock::Create(Ctx, "entry", F);
  IRBuilder<> Builder(BB);
  Builder.SetCurrentDebugLocation(DILocation::get(Ctx, 2, 1, SP));
  Builder.CreateRetVoid();
  DIB.finalize();

  SmallVector<char, 0> ObjBuf;
  raw_svector_ostream OS(ObjBuf);
  legacy::PassManager PM;
  MCContext *MCCtx = nullptr;
  ASSERT_FALSE(TM.addPassesToEmitMC(PM, MCCtx, OS));
  PM.run(*M);
  EXPECT_FALSE(ObjBuf.empty());
}

TEST(AArch64InstructionSelector, ReuseTargetMachineAcrossContexts) {
  std::unique_ptr<TargetMachine> TM = createAArch64O0JITTargetMachine();
  ASSERT_NE(TM, nullptr);
  ASSERT_TRUE(TM->Options.EnableGlobalISel);

  // Destroy the first LLVMContext (and its DILocations) before selecting
  // another function with the same TargetMachine, then destroy the second
  // context before destroying TM.
  compileWithDebugLoc(*TM, "f1");
  compileWithDebugLoc(*TM, "f2");
}

} // namespace
