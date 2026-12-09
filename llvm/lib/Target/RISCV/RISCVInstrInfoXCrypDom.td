//===-- RISCVInstrInfoXCrypDom.td --------------------------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file describes the CrypDom ISA extension (xcrypdom0p1).
//
//===----------------------------------------------------------------------===//

// Signed 12-bit byte offset whose low 3 bits are zero (9-bit signed 8B-scaled,
// range [-2048, +2040] step 8).
def simm12_lsb000 : RISCVOp,
                    ImmLeaf<XLenVT, [{return isShiftedInt<9, 3>(Imm);}]> {
  let ParserMatchClass = SImmAsmOperand<12, "Lsb000">;
  let EncoderMethod = "getImmOpValue";
  let DecoderMethod = "decodeSImmOperand<12>";
  let OperandType = "OPERAND_SIMM12_LSB000";
  let MCOperandPredicate = [{
    int64_t Imm;
    if (!MCOp.evaluateAsConstantImm(Imm))
      return false;
    return isShiftedInt<9, 3>(Imm);
  }];
}

let DecoderNamespace = "XCrypDom" in {

// Field-domain load format (OPC_CUSTOM_0 = 0x0B):
//   imm[11:3] = signed 9-bit 8B-scaled offset, imm[2:0] = 3-bit FID.
class CDLoad_ri<bits<3> funct3, string opcodestr>
    : RVInst<(outs GPR:$rd), (ins GPR:$rs1, simm12_lsb000:$imm12, uimm3:$fid),
             opcodestr, "$rd, ${imm12}(${rs1}), $fid", [], InstFormatI> {
  bits<12> imm12;
  bits<3> fid;
  bits<5> rs1;
  bits<5> rd;

  let Inst{31-23} = imm12{11-3};
  let Inst{22-20} = fid;
  let Inst{19-15} = rs1;
  let Inst{14-12} = funct3;
  let Inst{11-7} = rd;
  let Inst{6-0} = OPC_CUSTOM_0.Value;

  let hasSideEffects = 0;
  let mayLoad = 1;
  let mayStore = 0;
}

// Field-domain store format (OPC_CUSTOM_0 = 0x0B):
//   imm[11:3] = signed 9-bit 8B-scaled offset, imm[2:0] = 3-bit FID.
class CDStore_rri<bits<3> funct3, string opcodestr>
    : RVInst<(outs), (ins GPR:$rs2, GPR:$rs1, simm12_lsb000:$imm12, uimm3:$fid),
             opcodestr, "$rs2, ${imm12}(${rs1}), $fid", [], InstFormatS> {
  bits<12> imm12;
  bits<3> fid;
  bits<5> rs2;
  bits<5> rs1;

  let Inst{31-25} = imm12{11-5};
  let Inst{24-20} = rs2;
  let Inst{19-15} = rs1;
  let Inst{14-12} = funct3;
  let Inst{11-10} = imm12{4-3};
  let Inst{9-7} = fid;
  let Inst{6-0} = OPC_CUSTOM_0.Value;

  let hasSideEffects = 0;
  let mayLoad = 0;
  let mayStore = 1;
}

// Unary domain management format (OPC_CUSTOM_2 = 0x5B, rs2 = x0).
class CDUnary_r<bits<7> funct7, bits<3> funct3, string opcodestr>
    : RVInst<(outs GPR:$rd), (ins GPR:$rs1),
             opcodestr, "$rd, $rs1", [], InstFormatR> {
  bits<5> rs1;
  bits<5> rd;

  let Inst{31-25} = funct7;
  let Inst{24-20} = 0b00000;
  let Inst{19-15} = rs1;
  let Inst{14-12} = funct3;
  let Inst{11-7} = rd;
  let Inst{6-0} = OPC_CUSTOM_2.Value;

  let mayLoad = 0;
  let mayStore = 0;
}

// Callee-save / callee-restore macro instruction (OPC_CUSTOM_2 = 0x5B).
class CDCallee_ri<bits<3> funct3, string opcodestr>
    : RVInst<(outs), (ins uimm5:$seq, GPR:$rs1, simm12_lo:$imm12),
             opcodestr, "$seq, ${imm12}(${rs1})", [], InstFormatI> {
  bits<12> imm12;
  bits<5> rs1;
  bits<5> seq;

  let Inst{31-20} = imm12;
  let Inst{19-15} = rs1;
  let Inst{14-12} = funct3;
  let Inst{11-7} = seq;
  let Inst{6-0} = OPC_CUSTOM_2.Value;

  let hasSideEffects = 1;
}

let Predicates = [HasVendorXCrypDom, IsRV64] in {

def CD_LF_D : CDLoad_ri<0b000, "lf.d">, Sched<[WriteCrypDomLDD, ReadMemBase]>;
def CD_LF_C : CDLoad_ri<0b001, "lf.c">, Sched<[WriteCrypDomLDD, ReadMemBase]>;
def CD_SF_D : CDStore_rri<0b010, "sf.d">, Sched<[WriteCrypDomSTD, ReadStoreData, ReadMemBase]>;
def CD_SF_C : CDStore_rri<0b011, "sf.c">, Sched<[WriteCrypDomSTD, ReadStoreData, ReadMemBase]>;

let hasSideEffects = 1 in
def CD_SETOID : CDUnary_r<0b0000000, 0b000, "setoid">,
                Sched<[WriteIALU, ReadIALU]>;

let hasSideEffects = 0 in
def CD_RSTOID : CDUnary_r<0b0000001, 0b000, "rstoid">,
                Sched<[WriteIALU, ReadIALU]>;

let mayLoad = 0, mayStore = 1 in
def CD_CALLEESAVE : CDCallee_ri<0b010, "calleesave">,
                    Sched<[WriteSTD, ReadMemBase]>;

let mayLoad = 1, mayStore = 0 in
def CD_CALLEERESTORE : CDCallee_ri<0b011, "calleerestore">,
                       Sched<[WriteLDD, ReadMemBase]>;

let isCall = 1, hasSideEffects = 1, mayLoad = 0, mayStore = 0 in
def CD_SWITCHS : RVInst<(outs GPR:$rd), (ins GPR:$rs1, GPR:$rs2),
                        "switchs", "$rd, $rs1, $rs2", [], InstFormatR>,
                 Sched<[WriteJalr, ReadJalr]> {
  bits<5> rs2;
  bits<5> rs1;
  bits<5> rd;

  let Inst{31-25} = 0b0000000;
  let Inst{24-20} = rs2;
  let Inst{19-15} = rs1;
  let Inst{14-12} = 0b100;
  let Inst{11-7} = rd;
  let Inst{6-0} = OPC_CUSTOM_2.Value;
}

let hasSideEffects = 1, mayLoad = 0, mayStore = 0 in
def CD_CRYPDEBUG : RVInst<(outs GPR:$rd), (ins GPR:$rs1, simm12_lo:$imm12),
                          "crypdebug", "$rd, $rs1, $imm12", [], InstFormatI>,
                   Sched<[WriteIALU, ReadIALU]> {
  bits<12> imm12;
  bits<5> rs1;
  bits<5> rd;

  let Inst{31-20} = imm12;
  let Inst{19-15} = rs1;
  let Inst{14-12} = 0b111;
  let Inst{11-7} = rd;
  let Inst{6-0} = OPC_CUSTOM_2.Value;
}

} // Predicates = [HasVendorXCrypDom, IsRV64]
} // DecoderNamespace = "XCrypDom"

//===----------------------------------------------------------------------===//
// SelectionDAG Patterns for CrypDom Intrinsics
//===----------------------------------------------------------------------===//

def cd_uimm3_timm : TImmLeaf<XLenVT, [{return isUInt<3>(Imm);}]>;

// CrypDom SWITCHS raw-boundary call SDNode & Pseudos
def riscv_cd_switchs_call : RVSDNode<"CD_SWITCHS_CALL", SDT_RISCVCall,
                                     [SDNPHasChain, SDNPOptInGlue,
                                      SDNPOutGlue, SDNPVariadic]>;

let Predicates = [HasVendorXCrypDom, IsRV64], isCall = 1, Defs = [X1] in {
  def PseudoCD_SWITCHS_IND
      : Pseudo<(outs), (ins GPRJALR:$rs1),
               [(riscv_cd_switchs_call GPRJALR:$rs1)]>,
        Sched<[WriteJalr, ReadJalr]>;

  let Defs = [X1, X6] in
  def PseudoCD_SWITCHS_DIR
      : Pseudo<(outs), (ins call_symbol:$func),
               [(riscv_cd_switchs_call tglobaladdr:$func)]>,
        Sched<[WriteIALU, WriteLDD, WriteJalr]>;
}

let Predicates = [HasVendorXCrypDom, IsRV64] in
def : Pat<(riscv_cd_switchs_call texternalsym:$func),
          (PseudoCD_SWITCHS_DIR texternalsym:$func)>;

let Predicates = [HasVendorXCrypDom, IsRV64] in {
  // Base+offset folding patterns (8-byte aligned signed 9-bit scaled offset)
  def : Pat<(int_riscv_crypdom_lf_d (add GPR:$rs1, simm12_lsb000:$imm), cd_uimm3_timm:$fid),
            (CD_LF_D GPR:$rs1, simm12_lsb000:$imm, cd_uimm3_timm:$fid)>;
  def : Pat<(int_riscv_crypdom_lf_c (add GPR:$rs1, simm12_lsb000:$imm), cd_uimm3_timm:$fid),
            (CD_LF_C GPR:$rs1, simm12_lsb000:$imm, cd_uimm3_timm:$fid)>;
  def : Pat<(int_riscv_crypdom_sf_d GPR:$rs2, (add GPR:$rs1, simm12_lsb000:$imm), cd_uimm3_timm:$fid),
            (CD_SF_D GPR:$rs2, GPR:$rs1, simm12_lsb000:$imm, cd_uimm3_timm:$fid)>;
  def : Pat<(int_riscv_crypdom_sf_c GPR:$rs2, (add GPR:$rs1, simm12_lsb000:$imm), cd_uimm3_timm:$fid),
            (CD_SF_C GPR:$rs2, GPR:$rs1, simm12_lsb000:$imm, cd_uimm3_timm:$fid)>;

  // Base-only patterns
  def : Pat<(int_riscv_crypdom_lf_d GPR:$rs1, cd_uimm3_timm:$fid),
            (CD_LF_D GPR:$rs1, 0, cd_uimm3_timm:$fid)>;
  def : Pat<(int_riscv_crypdom_lf_c GPR:$rs1, cd_uimm3_timm:$fid),
            (CD_LF_C GPR:$rs1, 0, cd_uimm3_timm:$fid)>;
  def : Pat<(int_riscv_crypdom_sf_d GPR:$rs2, GPR:$rs1, cd_uimm3_timm:$fid),
            (CD_SF_D GPR:$rs2, GPR:$rs1, 0, cd_uimm3_timm:$fid)>;
  def : Pat<(int_riscv_crypdom_sf_c GPR:$rs2, GPR:$rs1, cd_uimm3_timm:$fid),
            (CD_SF_C GPR:$rs2, GPR:$rs1, 0, cd_uimm3_timm:$fid)>;

  def : Pat<(int_riscv_crypdom_setoid GPR:$rs1),
            (CD_SETOID GPR:$rs1)>;
  def : Pat<(int_riscv_crypdom_rstoid GPR:$rs1),
            (CD_RSTOID GPR:$rs1)>;
}
