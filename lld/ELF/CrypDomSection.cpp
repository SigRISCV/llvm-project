//===- CrypDomSection.cpp -------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Merges per-TU .crypdom_meta sections into a single allocatable
// .crypdom_header section (SHT_RISCV_CRYPDOM / PT_RISCV_CRYPDOM) consumed by
// FreeBSD's kernel and rtld-elf two-level domain loader.
//
// Per-TU .crypdom_meta input record layout (32 bytes, little-endian):
//   +0  uint64_t field_addr  (R_RISCV_64 reloc to target field symbol+addend)
//   +8  uint64_t owner_sym   (optional R_RISCV_64 reloc to owner object sym)
//   +16 uint64_t target_sym  (optional R_RISCV_64 reloc to pointee object sym)
//   +24 uint8_t  fid         (0..7, Paper Table 4)
//   +25 uint8_t  form_r      (0 = SF.D, 1 = SF.C)
//   +26 uint8_t  owner_kind  (0 = PC/GOT, 1 = GlobalObject, 2 = TLS)
//   +27 uint8_t  target_kind (0 = NONE, 1 = GlobalObject, 2 = PC, 3 = RAW)
//   +28 uint32_t count       (contiguous 8B element count, >= 1)
//
//===----------------------------------------------------------------------===//

#include "CrypDomSection.h"
#include "Config.h"
#include "InputFiles.h"
#include "InputSection.h"
#include "OutputSections.h"
#include "Symbols.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/Support/Endian.h"

using namespace llvm;
using namespace llvm::ELF;
using namespace llvm::object;
using namespace llvm::support::endian;
using namespace lld;
using namespace lld::elf;

namespace {

constexpr uint32_t kCrypDomMagic = 0x4D445243U; // "CRDM"
constexpr uint32_t kCrypDomVersion = 1U;

constexpr uint32_t kObjPcGot = 0x00000000U;
constexpr uint32_t kObjTls = 0xFFFFFFFFU;

constexpr uint32_t kTgtNone = 0x00000000U;
constexpr uint32_t kTgtRaw = 0xFFFFFFFEU;
constexpr uint32_t kTgtPc = 0xFFFFFFFFU;

constexpr uint16_t kRecRo = 0x0001U;

constexpr size_t kInputEntrySize = 32;
constexpr size_t kHeaderSize = 48;
constexpr size_t kOutputRecordSize = 24;

struct RelocRef {
  Symbol *sym = nullptr;
  int64_t addend = 0;
};

} // namespace

CrypDomHeaderSection::CrypDomHeaderSection(Ctx &ctx)
    : SyntheticSection(ctx, ".crypdom_header", SHT_RISCV_CRYPDOM, SHF_ALLOC,
                       /*addralign=*/8) {}

size_t CrypDomHeaderSection::getSize() const {
  return kHeaderSize + records.size() * kOutputRecordSize;
}

void CrypDomHeaderSection::writeTo(uint8_t *buf) {
  const uint64_t hdrVA = getVA();

  // Write 48-byte crypdom_header_t
  write32le(buf + 0, kCrypDomMagic);
  write32le(buf + 4, kCrypDomVersion);
  write64le(buf + 8, idCount);
  write64le(buf + 16, 0); // got_offset (unified into records)
  write64le(buf + 24, 0); // got_count
  write64le(buf + 32, kHeaderSize);
  write64le(buf + 40, records.size());

  uint8_t *p = buf + kHeaderSize;
  for (const Record &r : records) {
    int64_t relAddr = 0;
    if (r.fieldSym != nullptr) {
      if (r.objId == kObjTls) {
        // For STT_TLS symbols, getVA(ctx, addend) returns the TLS offset.
        relAddr = static_cast<int64_t>(r.fieldSym->getVA(ctx, r.fieldAddend));
      } else {
        uint64_t fieldVA = r.fieldSym->getVA(ctx, r.fieldAddend);
        relAddr = static_cast<int64_t>(fieldVA) - static_cast<int64_t>(hdrVA);
      }
    }

    uint16_t recFlags = r.flags;
    if (r.objId != kObjTls) {
      if (auto *d = dyn_cast_or_null<Defined>(r.fieldSym)) {
        if (d->section) {
          if (const OutputSection *os = d->section->getOutputSection()) {
            if ((os->flags & SHF_WRITE) == 0)
              recFlags |= kRecRo;
          }
        }
      }
    }
    write64le(p + 0, static_cast<uint64_t>(relAddr));
    write32le(p + 8, r.objId);
    write32le(p + 12, r.targetId);
    p[16] = r.fid;
    p[17] = r.formR;
    write16le(p + 18, recFlags);
    write32le(p + 20, r.count);
    p += kOutputRecordSize;
  }
}

void elf::mergeCrypDomMetaSections(Ctx &ctx) {
  if (ctx.arg.relocatable || ctx.arg.emachine != EM_RISCV || !ctx.arg.is64)
    return;

  SmallVector<InputSectionBase *, 0> metaSections;
  llvm::erase_if(ctx.inputSections, [&](InputSectionBase *s) {
    if (s->name == ".crypdom_meta") {
      if (s->isLive())
        metaSections.push_back(s);
      s->markDead();
      return true;
    }
    return false;
  });

  if (metaSections.empty() && !ctx.arg.crypdom)
    return;

  auto hdr = std::make_unique<CrypDomHeaderSection>(ctx);

  // Map canonical global object identity (InputSectionBase*, offset) -> 1-based ID.
  DenseMap<std::pair<const InputSectionBase *, uint64_t>, uint32_t> objIdMap;
  auto getOrAssignObjId = [&](Symbol *sym, int64_t addend) -> uint32_t {
    if (auto *d = dyn_cast_or_null<Defined>(sym)) {
      if (d->section != nullptr) {
        auto key = std::make_pair(
            static_cast<const InputSectionBase *>(d->section),
            static_cast<uint64_t>(d->value + addend));
        auto it = objIdMap.find(key);
        if (it != objIdMap.end())
          return it->second;
        uint32_t newId = static_cast<uint32_t>(objIdMap.size() + 1);
        objIdMap.try_emplace(key, newId);
        return newId;
      }
    }
    return 0;
  };

  for (InputSectionBase *sec : metaSections) {
    ArrayRef<uint8_t> data = sec->content();
    if (data.size() < kInputEntrySize || (data.size() % kInputEntrySize) != 0)
      continue;

    auto *file = sec->getFile<ELF64LE>();
    if (!file)
      continue;

    // Index relocations by byte offset within this .crypdom_meta section.
    DenseMap<uint64_t, RelocRef> relocMap;
    const RelsOrRelas<ELF64LE> ror = sec->relsOrRelas<ELF64LE>();
    if (ror.areRelocsCrel()) {
      for (const auto &rel : ror.crels) {
        Symbol &sym = file->getSymbol(rel.getSymbol(false));
        relocMap.try_emplace(rel.r_offset, RelocRef{&sym, rel.r_addend});
      }
    } else {
      for (const auto &rel : ror.relas) {
        Symbol &sym = file->getSymbol(rel.getSymbol(false));
        relocMap.try_emplace(rel.r_offset, RelocRef{&sym, rel.r_addend});
      }
    }

    const size_t numEntries = data.size() / kInputEntrySize;
    for (size_t i = 0; i < numEntries; ++i) {
      const size_t base = i * kInputEntrySize;
      auto fieldIt = relocMap.find(base + 0);
      if (fieldIt == relocMap.end() || fieldIt->second.sym == nullptr)
        continue;

      Symbol *fieldSym = fieldIt->second.sym;
      int64_t fieldAddend = fieldIt->second.addend;

      // Skip entries whose target field section was garbage-collected.
      uint16_t flags = 0;
      if (auto *d = dyn_cast<Defined>(fieldSym)) {
        if (d->section != nullptr) {
          if (!d->section->isLive())
            continue;
        }
      }

      uint8_t fid = data[base + 24] & 7U;
      uint8_t formR = data[base + 25] ? 1U : 0U;
      uint8_t ownerKind = data[base + 26];
      uint8_t targetKind = data[base + 27];
      uint32_t count = read32le(data.data() + base + 28);
      if (count == 0)
        count = 1;

      uint32_t objId = kObjPcGot;
      if (ownerKind == 0) {
        objId = kObjPcGot;
      } else if (ownerKind == 1) {
        auto ownerIt = relocMap.find(base + 8);
        if (ownerIt == relocMap.end())
          continue;
        objId = getOrAssignObjId(ownerIt->second.sym, ownerIt->second.addend);
        if (objId == 0)
          continue;
      } else if (ownerKind == 2) {
        objId = kObjTls;
        flags = 0; // TLS is always writable per-thread memory
      } else {
        continue;
      }

      uint32_t targetId = kTgtNone;
      if (targetKind == 0) {
        targetId = kTgtNone;
      } else if (targetKind == 1) {
        auto tgtIt = relocMap.find(base + 16);
        if (tgtIt != relocMap.end()) {
          uint32_t tid =
              getOrAssignObjId(tgtIt->second.sym, tgtIt->second.addend);
          targetId = (tid != 0) ? tid : kTgtRaw;
        } else {
          targetId = kTgtNone;
        }
      } else if (targetKind == 2) {
        targetId = kTgtPc;
      } else if (targetKind == 3) {
        targetId = kTgtRaw;
      }

      CrypDomHeaderSection::Record rec;
      rec.fieldSym = fieldSym;
      rec.fieldAddend = fieldAddend;
      rec.objId = objId;
      rec.targetId = targetId;
      rec.fid = fid;
      rec.formR = formR;
      rec.flags = flags;
      rec.count = count;
      hdr->records.push_back(rec);
    }
  }

  hdr->idCount = objIdMap.size();
  ctx.in.crypdomHeader = std::move(hdr);
  ctx.inputSections.push_back(ctx.in.crypdomHeader.get());
}
