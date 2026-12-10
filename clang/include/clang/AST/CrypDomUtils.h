//===--- CrypDomUtils.h - CrypDom AST type/decl helpers ---------*- C++ -*-===//
//
// Part of the CrypDom compiler (RISC-V cryptographic data ownership).
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_AST_CRYPDOMUTILS_H
#define LLVM_CLANG_AST_CRYPDOMUTILS_H

#include "clang/AST/Attr.h"
#include "clang/AST/Decl.h"
#include "clang/AST/Type.h"
#include "clang/Basic/SourceManager.h"
#include "llvm/ADT/StringRef.h"

namespace clang {
namespace crypdom {

/// Paper Table 4: 3-bit Field IDs (FID).
enum CrypDomFID : unsigned {
  FID_D    = 0, // Data / __rand
  FID_CP   = 1, // Code / function pointer
  FID_DP   = 2, // Data pointer
  FID_SP   = 3, // Spill slot
  FID_CS   = 4, // Callee-saved register
  FID_GP   = 5, // Global object table (.crypdom_got)
  FID_RSV0 = 6,
  FID_RSV1 = 7,
};

/// Check if QualType has an explicit crypdom_raw attribute in its sugar chain,
/// or refers to a typedef/record marked crypdom_raw.
inline bool hasCrypDomRawType(QualType T) {
  while (!T.isNull()) {
    if (const auto *AT = dyn_cast<AttributedType>(T.getTypePtr())) {
      if (AT->getAttrKind() == attr::CrypDomRaw)
        return true;
      T = AT->getModifiedType();
      continue;
    }
    if (const auto *TT = dyn_cast<TypedefType>(T.getTypePtr())) {
      if (TT->getDecl()->hasAttr<CrypDomRawAttr>())
        return true;
      T = TT->desugar();
      continue;
    }
    if (const auto *PT = dyn_cast<ParenType>(T.getTypePtr())) {
      T = PT->getInnerType();
      continue;
    }
    if (const auto *RD = T->getAsRecordDecl()) {
      if (RD->hasAttr<CrypDomRawAttr>())
        return true;
    }
    break;
  }
  return false;
}

/// Check if QualType has an explicit crypdom_rand attribute in its sugar chain.
inline bool hasCrypDomRandType(QualType T) {
  while (!T.isNull()) {
    if (const auto *AT = dyn_cast<AttributedType>(T.getTypePtr())) {
      if (AT->getAttrKind() == attr::CrypDomRand)
        return true;
      T = AT->getModifiedType();
      continue;
    }
    if (const auto *TT = dyn_cast<TypedefType>(T.getTypePtr())) {
      if (TT->getDecl()->hasAttr<CrypDomRandAttr>())
        return true;
      T = TT->desugar();
      continue;
    }
    if (const auto *PT = dyn_cast<ParenType>(T.getTypePtr())) {
      T = PT->getInnerType();
      continue;
    }
    break;
  }
  return false;
}

inline bool isCrypDomRaw(QualType T, const Decl *D = nullptr) {
  if (D && D->hasAttr<CrypDomRawAttr>())
    return true;
  return hasCrypDomRawType(T);
}

inline bool isCrypDomRand(QualType T, const Decl *D = nullptr) {
  if (D && D->hasAttr<CrypDomRandAttr>())
    return true;
  return hasCrypDomRandType(T);
}

/// True for library functions that accept CrypDom-instrumented callbacks safely
/// (FreeBSD kernel signal delivery, pthread_create, or libcrypdom wrappers).
inline bool isCrypDomCallbackSafeExtern(llvm::StringRef Name) {
  return Name == "signal" || Name == "sigaction" || Name == "bsd_signal" ||
         Name == "sysv_signal" || Name == "pthread_create" ||
         Name == "qsort" || Name == "qsort_r" || Name == "bsearch" ||
         Name == "atexit" || Name == "at_quick_exit" || Name == "on_exit";
}

/// True for functions implemented in libcrypdom (compiled WITH -mcrypdom) that
/// should NOT be treated as external raw libc functions.
inline bool isLibCrypDomFunction(llvm::StringRef Name) {
  return Name == "qsort" || Name == "bsearch" ||
         Name == "getopt" || Name == "getopt_long" ||
         Name == "pthread_create" || Name == "pthread_join" ||
         Name == "pthread_once" || Name == "pthread_key_create" ||
         Name == "pthread_key_delete" || Name == "pthread_getspecific" ||
         Name == "pthread_setspecific" ||
         Name == "atexit" || Name == "exit" ||
         Name == "__crypdom_wrap_argv" || Name == "__crypdom_wrap_envp";
}

/// True if a FunctionDecl is external raw (uninstrumented) code:
/// explicitly marked __raw, or an undefined extern declared in a system header
/// (excluding libcrypdom functions).
inline bool isExternalRawFunction(const FunctionDecl *FD,
                                  const SourceManager &SM) {
  if (!FD)
    return false;
  if (FD->hasAttr<CrypDomRawAttr>())
    return true;
  if (FD->isDefined())
    return false;
  if (FD->getIdentifier() && isLibCrypDomFunction(FD->getName()))
    return false;
  SourceLocation Loc = FD->getLocation();
  if (Loc.isValid() && SM.isInSystemHeader(Loc))
    return true;
  return false;
}

/// True if a VarDecl is an external raw (uninstrumented) global variable
/// (explicitly __raw, or extern declared in a system header like errno/stdin).
inline bool isExternalRawGlobal(const VarDecl *VD, const SourceManager &SM) {
  if (!VD)
    return false;
  if (VD->hasAttr<CrypDomRawAttr>() || hasCrypDomRawType(VD->getType()))
    return true;
  if (VD->hasDefinition() == VarDecl::DeclarationOnly) {
    SourceLocation Loc = VD->getLocation();
    if (Loc.isValid() && SM.isInSystemHeader(Loc))
      return true;
  }
  return false;
}

/// True if a scalar QualType (possibly with FieldDecl/VarDecl) is a protected
/// CrypDom pointer (non-__raw pointer).
inline bool isProtectedPointer(QualType T, const Decl *D = nullptr) {
  if (T.isNull() || isCrypDomRaw(T, D))
    return false;
  return T->isPointerType();
}

/// True if a scalar QualType is a protected CrypDom __rand 64-bit value
/// (or any non-__raw 64-bit scalar when ProtectAll64Bit is true).
inline bool isProtectedData(const ASTContext &Ctx, QualType T,
                            const Decl *D = nullptr,
                            bool ProtectAll64Bit = false) {
  if (T.isNull() || isCrypDomRaw(T, D))
    return false;
  if (T->isPointerType() || T->isAggregateType() || T->isVoidType() ||
      T->isIncompleteType())
    return false;
  if (Ctx.getTypeSize(T) != 64)
    return false;
  if (isCrypDomRand(T, D))
    return true;
  if (ProtectAll64Bit && (T->isIntegerType() || T->isFloatingType() ||
                          T->isEnumeralType()))
    return true;
  return false;
}

} // namespace crypdom
} // namespace clang

#endif // LLVM_CLANG_AST_CRYPDOMUTILS_H
