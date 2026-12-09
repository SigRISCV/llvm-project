//===- CrypDomSection.h -----------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLD_ELF_CRYPDOM_SECTION_H
#define LLD_ELF_CRYPDOM_SECTION_H

#include "SyntheticSections.h"
#include "llvm/ADT/SmallVector.h"
#include <cstdint>

namespace lld::elf {

class Symbol;

class CrypDomHeaderSection final : public SyntheticSection {
public:
  struct Record {
    Symbol *fieldSym = nullptr;
    int64_t fieldAddend = 0;
    uint32_t objId = 0;
    uint32_t targetId = 0;
    uint8_t fid = 0;
    uint8_t formR = 0;
    uint16_t flags = 0;
    uint32_t count = 1;
  };

  explicit CrypDomHeaderSection(Ctx &ctx);
  size_t getSize() const override;
  void writeTo(uint8_t *buf) override;

  uint64_t idCount = 0;
  llvm::SmallVector<Record, 0> records;
};

void mergeCrypDomMetaSections(Ctx &ctx);

} // namespace lld::elf

#endif
