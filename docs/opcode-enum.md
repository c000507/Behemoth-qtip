# NEURON_ISA_TPB_OPCODE enum (complete)

Source: `readelf --debug-dump=info` on `/opt/aws/neuron/lib/libnrt.so` (aws-neuronx-runtime-lib **2.33.10**, inf2 box `i-0d217868b7e820b00`). Enum type `NEURON_ISA_TPB_OPCODE`, `DW_AT_const_value` per `DW_TAG_enumerator`. Values consistent across every compilation-unit copy (0 conflicts).

- **171 opcodes**, values 1..255 (gaps = unassigned).
- **94 documented** (>=1 signal), **77 undocumented** (no signal).

## Signals

Each opcode is marked against three independent sources:

| signal | source | meaning |
|---|---|---|
| **O** (oracle) | `tools/oracle_sg00/*/` engine streams (`PE0/DVE0/Activation0/Pool0/SP0.bin`, byte0 of each 64B slot) | compiler actually emits it |
| **D** (doc) | `docs/*.md` + `tools/*.md` (`opNN`, `opcode 0xNN`, `NAME(NNN)`, neff-isa-sp "Opcodes seen" table) | referenced/reverse-engineered in repo |
| **S** (struct) | `tools/neff-isa-fields.json` struct family name-mapped to opcode | decoded byte layout exists |

**Undocumented = no O, no D, no S.** Struct mapping is name-based (confirmed dispatch `dispatch-v1.json`: 1→S3_LW, 2→S3D3_MM; direct PSEUDO_* name matches; clear conventions) — heuristic, audit before relying on it.

Oracle-used opcodes (15): 1, 2, 33, 35, 65, 66, 67, 72, 73, 160, 164, 177, 193, 204, 212

## Full enum

| # | hex | name | description | cat | O | D | S |
|---:|---|---|---|---|:--:|:--:|---|
| 1 | 0x01 | LDWEIGHTS | Load weights into PE (LDWEIGHTS). Pairs with MATMUL. | weight/matmul | Y | Y | S3_LW |
| 2 | 0x02 | MATMUL | PE matrix multiply (MATMUL), accumulate into PSUM. | weight/matmul | Y | Y | S3D3_MM |
| 3 | 0x03 | PE_REG_WRITE | Write value into PE register. | weight/matmul |  | Y |  |
| 4 | 0x04 | WEIGHT_MASK | PE weight mask. | weight/matmul |  | Y |  |
| 5 | 0x05 | WEIGHT_SHIFT | PE weight shift. | weight/matmul |  | Y |  |
| 6 | 0x06 | LDTAGS | Load tags. | weight/matmul |  |  |  |
| 7 | 0x07 | MATMUL_SPARSE | Sparse matmul. | weight/matmul |  |  |  |
| 8 | 0x08 | PE_MANAGE_SEED | PE seed management (v2-only). | weight/matmul |  | Y |  |
| 9 | 0x09 | LDWEIGHTS_MX | Load weights, MX (mixed-precision) format. | weight/matmul |  |  | SMX1_LW |
| 10 | 0x0a | MATMUL_MX | MX matmul (v2-only); inst_word_len reused as payload selector. | weight/matmul |  | Y | SMX1D3_MM |
| 33 | 0x21 | ACTIVATE | Activation engine pass (ACTIVATE). | activation | Y | Y | S3D3_AC |
| 34 | 0x22 | ACTIVATE_QUANTIZE | Activation + quantize. | activation |  |  | S3D3_AQ |
| 35 | 0x23 | ACTIVATION_TABLE_LOAD | Load activation function table (LUT set). | activation | Y | Y |  |
| 36 | 0x24 | ACTIVATION_READ_ACCUMULATOR | Read activation from accumulator. | activation |  |  |  |
| 37 | 0x25 | ACTIVATE2 | Second activation variant. | activation |  |  |  |
| 48 | 0x30 | EXPONENTIAL | Exponential. | activation |  |  |  |
| 65 | 0x41 | TENSOR_TENSOR_ARITH_OP | Tensor-tensor arithmetic op (DVE). | tensor arith/bitvec | Y | Y | S3S3D3_TT |
| 66 | 0x42 | TENSOR_REDUCE_ARITH_OP | Tensor reduce arithmetic op (DVE). | tensor arith/bitvec | Y | Y |  |
| 67 | 0x43 | TENSOR_SCALAR_ARITH_OP | Tensor-scalar arithmetic op (DVE). | tensor arith/bitvec | Y | Y | S3D3_TS |
| 68 | 0x44 | TENSOR_SCALAR_PTR_ARITH_OP | Tensor-scalar-pointer arithmetic op. | tensor arith/bitvec |  |  |  |
| 69 | 0x45 | POOL | Pooling. | tensor arith/bitvec |  |  |  |
| 70 | 0x46 | COPY | Copy. | tensor arith/bitvec |  |  |  |
| 71 | 0x47 | CAST | Cast / dtype convert. | tensor arith/bitvec |  |  |  |
| 72 | 0x48 | RECIPROCAL | Reciprocal. | tensor arith/bitvec | Y |  |  |
| 73 | 0x49 | MEMSET | Memory set (fill). | tensor arith/bitvec | Y | Y |  |
| 74 | 0x4a | REG_LOAD | Register load. | tensor arith/bitvec |  | Y |  |
| 75 | 0x4b | REG_STORE | Register store. | tensor arith/bitvec |  |  |  |
| 76 | 0x4c | REG_SHUFFLE | Register shuffle. | tensor arith/bitvec |  |  |  |
| 77 | 0x4d | RNG | Random number generation. | tensor arith/bitvec |  |  |  |
| 78 | 0x4e | TENSOR_CUMULATIVE_ARITH_OP | Tensor cumulative arithmetic op. | tensor arith/bitvec |  |  |  |
| 79 | 0x4f | TENSOR_SCALAR_PTR_MULTI_ARITH | Tensor-scalar-pointer multi arithmetic. | tensor arith/bitvec |  |  |  |
| 81 | 0x51 | TENSOR_TENSOR_BITVEC_OP | Tensor-tensor bitvec (AND/OR/XOR) op. | tensor arith/bitvec |  | Y |  |
| 82 | 0x52 | TENSOR_REDUCE_BITVEC_OP | Tensor reduce bitvec op. | tensor arith/bitvec |  | Y |  |
| 83 | 0x53 | TENSOR_SCALAR_BITVEC_OP | Tensor-scalar bitvec op (shift/mask). | tensor arith/bitvec |  | Y |  |
| 84 | 0x54 | TENSOR_SCALAR_PTR_BITVEC_OP | Tensor-scalar-pointer bitvec op. | tensor arith/bitvec |  | Y |  |
| 88 | 0x58 | MAX_POOL_SELECT | Max pool select. | tensor arith/bitvec |  |  |  |
| 89 | 0x59 | TOP_K | Top-K. | tensor arith/bitvec |  |  |  |
| 94 | 0x5e | TENSOR_CUMULATIVE_BITVEC_OP | Tensor cumulative bitvec op. | tensor arith/bitvec |  | Y |  |
| 95 | 0x5f | TENSOR_SCALAR_PTR_MULTI_BITVEC | Tensor-scalar-pointer multi bitvec. | tensor arith/bitvec |  | Y |  |
| 96 | 0x60 | BATCH_NORM_STATS | Batch norm stats. | batch norm |  |  | S2_BN |
| 97 | 0x61 | BATCH_NORM_STATS2 | Batch norm stats (variant 2). | batch norm |  |  |  |
| 98 | 0x62 | BATCH_NORM_AGGREGATE | Batch norm aggregate. | batch norm |  |  |  |
| 99 | 0x63 | BATCH_NORM_GRAD_ACCUMULATE | Batch norm grad accumulate. | batch norm |  |  |  |
| 100 | 0x64 | BATCH_NORM_PARAM_LOAD | Batch norm param load. | batch norm |  |  |  |
| 101 | 0x65 | BATCH_NORM_BACK_PROP | Batch norm back prop. | batch norm |  |  |  |
| 102 | 0x66 | LOAD_PARAMETER_RAM | Load parameter RAM. | batch norm |  |  |  |
| 103 | 0x67 | POOL_BUFFER_LOAD | Pool buffer load. | batch norm |  |  |  |
| 104 | 0x68 | GATHER | Gather (indirect index). | misc compute |  | Y | S4D4_GT |
| 105 | 0x69 | LOAD_MASK_SELECT | Load mask select. | misc compute |  |  |  |
| 106 | 0x6a | STREAM_SHUFFLE | Stream shuffle. | misc compute |  |  |  |
| 107 | 0x6b | STREAM_TRANSPOSE | Stream transpose (bulk, DVE). | misc compute |  | Y |  |
| 108 | 0x6c | MAX8 | 8-bit max. | misc compute |  |  |  |
| 109 | 0x6d | MATCH_VALUE_LOAD | Match value load. | misc compute |  |  |  |
| 110 | 0x6e | FIND_INDEX8 | Find index (8-bit). | misc compute |  |  |  |
| 111 | 0x6f | MATCH_REPLACE8 | Match replace (8-bit). | misc compute |  |  |  |
| 112 | 0x70 | TENSOR_SCALAR_IMM_LD_ARITH | Tensor-scalar immediate load arithmetic. | misc compute |  |  |  |
| 113 | 0x71 | TENSOR_SCALAR_IMM_LD_BITVEC | Tensor-scalar immediate load bitvec. | misc compute |  | Y |  |
| 114 | 0x72 | COPY_PREDICATED | Predicated copy. | misc compute |  | Y |  |
| 115 | 0x73 | ROI_ALIGN | ROI align. | misc compute |  |  |  |
| 116 | 0x74 | TENSOR_SCALAR_ADDR | Tensor-scalar address. | misc compute |  |  |  |
| 118 | 0x76 | RAND | Random (RAND). | misc compute |  |  | D4_RAND, S1_RAND |
| 119 | 0x77 | RAND_GET_STATE | RAND get state. | misc compute |  |  |  |
| 120 | 0x78 | RAND_SET_STATE | RAND set state. | misc compute |  |  |  |
| 121 | 0x79 | EMBEDDING_UPDATE | Embedding update. | misc compute |  | Y |  |
| 122 | 0x7a | LOAD_POOL_ARGUMENT | Load pool argument. | misc compute |  | Y |  |
| 123 | 0x7b | TENSOR_DEQUANTIZE | Tensor dequantize (v3/v4 struct; DEAD on trn1 per probes). | misc compute |  | Y | S3D3_TENS_DEQUANT |
| 124 | 0x7c | CROSS_LANE_REDUCE_ARITH | Cross-lane reduce arithmetic. | misc compute |  |  |  |
| 125 | 0x7d | CROSS_LANE_REDUCE_BITVEC | Cross-lane reduce bitvec. | misc compute |  | Y |  |
| 126 | 0x7e | IOTA | Iota (index generator). | misc compute |  |  | D4_IOTA |
| 127 | 0x7f | DROPOUT | Dropout. | misc compute |  |  | S3D3_DROPOUT |
| 129 | 0x81 | JPEG_DECODE | JPEG decode. | misc compute |  |  |  |
| 130 | 0x82 | TRANSPOSE_BATCH_NORM_STATS2 | Transpose batch norm stats2. | misc compute |  |  |  |
| 131 | 0x83 | TRANSPOSE_TENSOR_REDUCE_ARITH_OP | Transpose tensor reduce arithmetic. | misc compute |  |  |  |
| 132 | 0x84 | TRANSPOSE_TENSOR_REDUCE_BITVEC_OP | Transpose tensor reduce bitvec. | misc compute |  |  |  |
| 133 | 0x85 | CUSTOM_OP_HEADER | Custom op header. | misc compute |  |  | CUSTOM_OP_HEADER |
| 134 | 0x86 | CUSTOM_OP_PAYLOAD | Custom op payload. | misc compute |  |  | CUSTOM_OP_PAYLOAD |
| 135 | 0x87 | TENSOR_SCALAR_PTR_MULTI_DUAL_ARITH | Tensor-scalar-pointer multi dual arithmetic. | misc compute |  |  |  |
| 136 | 0x88 | TENSOR_SCALAR_PTR_MULTI_DUAL_BITVEC | Tensor-scalar-pointer multi dual bitvec. | misc compute |  | Y |  |
| 138 | 0x8a | TENSOR_TENSOR_ADD_BF16 | Tensor-tensor add BF16. | misc compute |  |  |  |
| 139 | 0x8b | TENSOR_TENSOR_MULT_BF16 | Tensor-tensor mult BF16. | misc compute |  |  |  |
| 140 | 0x8c | TENSOR_REDUCE_ADD_BF16 | Tensor reduce add BF16. | misc compute |  |  |  |
| 141 | 0x8d | TENSOR_REDUCE_MAX_BF16 | Tensor reduce max BF16. | misc compute |  |  |  |
| 142 | 0x8e | BATCH_NORM_PARAM_LOAD2 | Batch norm param load (variant 2). | misc compute |  |  | S2_BNPL2 |
| 143 | 0x8f | TENSOR_TENSOR_SUB_BF16 | Tensor-tensor sub BF16. | misc compute |  |  |  |
| 146 | 0x92 | TENSOR_SCALAR_AFFINE_SELECT | Tensor-scalar affine select. | misc compute |  |  |  |
| 147 | 0x93 | TRANSPOSE_TENSOR_SCALAR_ARITH_OP | Transpose tensor-scalar arithmetic. | misc compute |  |  |  |
| 148 | 0x94 | BATCH_NORM_GRAD_ACCUMULATE2 | Batch norm grad accumulate (variant 2). | misc compute |  |  |  |
| 149 | 0x95 | MODIFY_POOL_CONFIG | Modify pool config. | misc compute |  |  | MODIFY_POOL_CONFIG |
| 150 | 0x96 | SORT | Sort. | misc compute |  |  |  |
| 152 | 0x98 | TENSOR_SCALAR_SELECT | Tensor-scalar select. | misc compute |  | Y | S3D3_TS_SELECT |
| 153 | 0x99 | CAST_PREDICATED | Predicated cast. | misc compute |  |  |  |
| 154 | 0x9a | TENSOR_SCALAR_CACHE_REDUCE | Tensor-scalar cache reduce. | misc compute |  |  |  |
| 155 | 0x9b | DVE_READ_ACCUMULATOR | DVE read accumulator. | misc compute |  |  |  |
| 156 | 0x9c | TENSOR_REDUCE_RANGE_CHECK | Tensor reduce range check. | misc compute |  |  |  |
| 157 | 0x9d | SCALAR_TENSOR_TENSOR_ARITH | Scalar-tensor-tensor arithmetic. | misc compute |  |  |  |
| 158 | 0x9e | SCALAR_TENSOR_TENSOR_BITVEC | Scalar-tensor-tensor bitvec. | misc compute |  | Y |  |
| 159 | 0x9f | ENGINE_NOP | Engine NOP. | control |  | Y |  |
| 160 | 0xa0 | EVENT_SEMAPHORE | Event semaphore (wait/update). | control | Y | Y |  |
| 161 | 0xa1 | HALT | Halt. | control |  | Y |  |
| 162 | 0xa2 | DRAIN | Drain. | control |  | Y |  |
| 163 | 0xa3 | INSTRUCTION_FLUSH | Instruction flush. | control |  |  |  |
| 164 | 0xa4 | NOP | NOP. | control | Y | Y | CTRL_NO |
| 165 | 0xa5 | WRITE | Write. | control |  | Y | CTRL_WR |
| 166 | 0xa6 | NOTIFY | Notify. | control |  | Y |  |
| 167 | 0xa7 | MOVE | Move. | control |  | Y | CTRL_MV |
| 168 | 0xa8 | ALU_OP | ALU op. | control |  | Y | CTRL_AL |
| 169 | 0xa9 | COMPARE_BRANCH | Compare branch. | control |  | Y | CTRL_BR |
| 170 | 0xaa | TENSOR_LOAD | Tensor load. | control |  | Y |  |
| 171 | 0xab | TENSOR_STORE | Tensor store. | control |  | Y |  |
| 176 | 0xb0 | EVENT_SEMAPHORE_RANGE_CLEAR | Event semaphore range clear. | control |  | Y |  |
| 177 | 0xb1 | SET_ORDERING_MODE | Set ordering mode. | control | Y | Y |  |
| 178 | 0xb2 | MOVE_SHAPE | Move shape. | control |  |  |  |
| 179 | 0xb3 | POLL_SEM | Poll semaphore. | control |  | Y |  |
| 180 | 0xb4 | TEST_EVENT_SEM | Test event semaphore. | control |  | Y |  |
| 181 | 0xb5 | BRANCH_PREFETCH_HINT | Branch prefetch hint. | control |  | Y | CTRL_BR_HINT |
| 183 | 0xb7 | UCODE_CONFIG | UCode config. | dma |  |  |  |
| 184 | 0xb8 | DMAMEMCPY | DMA memory copy. | dma |  |  |  |
| 187 | 0xbb | DMA_INDIRECT | DMA indirect. | dma |  |  | DMA_INDIRECT1D |
| 188 | 0xbc | RANGE_SELECT | Range select. | dma |  |  |  |
| 189 | 0xbd | DMA_TRANSPOSE | DMA transpose. | dma |  |  | DMA_DIRECT2D_XPOSE |
| 190 | 0xbe | GET_SEQUENCE_BOUNDS | Get sequence bounds. | dma |  |  |  |
| 191 | 0xbf | SB2SB_COLLECTIVE | SB-to-SB collective. | dma |  |  |  |
| 193 | 0xc1 | PSEUDO_DMATRIGGER | Pseudo DMA trigger. | pseudo | Y | Y | PSEUDO_DMA_TRIGGER |
| 194 | 0xc2 | PSEUDO_DMAREARM | Pseudo DMA rearm. | pseudo |  |  | PSEUDO_DMA_REARM |
| 195 | 0xc3 | PSEUDO_DMABARRIER | Pseudo DMA barrier. | pseudo |  |  | PSEUDO_DMA_BARRIER |
| 196 | 0xc4 | PSEUDO_DMAMEMCPY_FULL_IND | Pseudo DMA memcpy full indirect. | pseudo |  |  | PSEUDO_DMA_MEMCPY_FULL_IND |
| 197 | 0xc5 | PSEUDO_SEMAPHORE_SET | Pseudo semaphore set. | pseudo |  |  | PSEUDO_SEMAPHORE_SET |
| 198 | 0xc6 | PSEUDO_LOAD_ACT_FUNC_SET | Pseudo load act func set. | pseudo |  |  | PSEUDO_LOAD_ACT_FUNC_SET |
| 199 | 0xc7 | PSEUDO_TRIGGER_ALL_REDUCE | Pseudo trigger all reduce. | pseudo |  |  | PSEUDO_TRIGGER_ALL_REDUCE |
| 200 | 0xc8 | PSEUDO_TRIGGER_COLLECTIVE | Pseudo trigger collective. | pseudo |  |  | PSEUDO_TRIGGER_COLLECTIVE |
| 201 | 0xc9 | PSEUDO_READ_VAR_ADDR | Pseudo read var addr. | pseudo |  |  |  |
| 202 | 0xca | PSEUDO_EMBEDDING_UPDATE | Pseudo embedding update. | pseudo |  |  | PSEUDO_EMBEDDING_UPDATE |
| 203 | 0xcb | PSEUDO_SEND_RECV | Pseudo send/recv. | pseudo |  |  | PSEUDO_SENDRECV |
| 204 | 0xcc | PSEUDO_BRANCH_LABEL | Pseudo branch label. | pseudo | Y | Y | PSEUDO_BRANCH_LABEL |
| 205 | 0xcd | PSEUDO_TENSOR_STORE | Pseudo tensor store. | pseudo |  | Y |  |
| 206 | 0xce | PSEUDO_TENSOR_LOAD | Pseudo tensor load. | pseudo |  | Y |  |
| 207 | 0xcf | PSEUDO_DMASWAP_QUEUE_SET | Pseudo DMA swap queue set. | pseudo |  |  | PSEUDO_DMA_SWAP_QUEUE_SET |
| 208 | 0xd0 | PSEUDO_SET_RNG_SEED | Pseudo set RNG seed. | pseudo |  |  | PSEUDO_SET_RNG_SEED |
| 209 | 0xd1 | PSEUDO_FUNCTION_BEGIN | Pseudo function begin. | pseudo |  |  | PSEUDO_FUNCTION_BEGIN |
| 210 | 0xd2 | PSEUDO_FUNCTION_RETURN | Pseudo function return. | pseudo |  |  | PSEUDO_FUNCTION_RETURN |
| 211 | 0xd3 | PSEUDO_FUNCTION_CALL | Pseudo function call. | pseudo |  |  | PSEUDO_FUNCTION_CALL |
| 212 | 0xd4 | PSEUDO_DMA_DIRECT2D | Pseudo DMA direct2D (Pool staging descs). | pseudo | Y | Y | PSEUDO_DMA_DIRECT2D |
| 213 | 0xd5 | PSEUDO_SYNC_BARRIER | Pseudo sync barrier. | pseudo |  |  | PSEUDO_SYNC_BARRIER |
| 214 | 0xd6 | PSEUDO_RANGE_CHECK | Pseudo range check. | pseudo |  |  | PSEUDO_RANGE_CHECK |
| 215 | 0xd7 | PSEUDO_JPEG_DECODE | Pseudo JPEG decode. | pseudo |  |  | PSEUDO_JPEG_DECODE |
| 216 | 0xd8 | PSEUDO_CORE_BARRIER | Pseudo core barrier. | pseudo |  |  | PSEUDO_CORE_BARRIER |
| 217 | 0xd9 | PSEUDO_TRIGGER_COLLECTIVE2 | Pseudo trigger collective2. | pseudo |  |  | PSEUDO_TRIGGER_COLLECTIVE2 |
| 218 | 0xda | PSEUDO_EXTENSION | Pseudo extension. | pseudo |  | Y |  |
| 219 | 0xdb | PSEUDO_CUR_PROCESSING_RANK_ID | Pseudo current processing rank id. | pseudo |  |  | PSEUDO_CUR_PROCESSING_RANK_ID |
| 220 | 0xdc | PSEUDO_GID_LOAD | Pseudo GID load. | pseudo |  |  |  |
| 221 | 0xdd | PSEUDO_BRANCH_PREFETCH_HINT | Pseudo branch prefetch hint. | pseudo |  |  | PSEUDO_BR_HINT |
| 222 | 0xde | PSEUDO_TENSOR_COMPLETION | Pseudo tensor completion. | pseudo |  |  | PSEUDO_TENSOR_COMPLETION |
| 223 | 0xdf | PSEUDO_INST | Pseudo inst. | pseudo |  |  |  |
| 224 | 0xe0 | SPARSITY_COMPRESS | Sparsity compress. | ext/sparsity |  |  |  |
| 225 | 0xe1 | SPARSITY_COMPRESS_TAG | Sparsity compress tag. | ext/sparsity |  |  |  |
| 226 | 0xe2 | RAND2 | RAND (variant 2). | ext/sparsity |  |  |  |
| 227 | 0xe3 | QUANTIZE_MX | Quantize MX. | ext/sparsity |  |  | S3DMX1_QUANT |
| 228 | 0xe4 | CONV_LUT_LOAD | Conv LUT load. | ext/sparsity |  |  | S2_CONVLUT |
| 229 | 0xe5 | TENSOR_TENSOR_SCAN_ARITH | Tensor-tensor scan arithmetic. | ext/sparsity |  |  |  |
| 230 | 0xe6 | TENSOR_SCALAR_CACHE_CUMULATIVE | Tensor-scalar cache cumulative. | ext/sparsity |  |  |  |
| 231 | 0xe7 | INDIRECT_COPY | Indirect copy. | ext/sparsity |  |  |  |
| 232 | 0xe8 | COPY_PREDICATED_SCALAR | Predicated copy scalar. | ext/sparsity |  |  | S3D3_CP_PRED_SCALAR |
| 233 | 0xe9 | DVE_READ_INDICES | DVE read indices. | ext/sparsity |  |  |  |
| 234 | 0xea | SELECT_REDUCE | Select reduce. | ext/sparsity |  |  |  |
| 235 | 0xeb | HINT | Hint. | ext/sparsity |  |  |  |
| 240 | 0xf0 | EXTENDED_INST | Extended instruction. | ext/sparsity |  |  |  |
| 241 | 0xf1 | DMA_GATHER_TRANSPOSE | DMA gather transpose. | ext/sparsity |  |  | DMA_GATHER_XPOSE |
| 242 | 0xf2 | NONZERO_WITH_COUNT | Nonzero with count. | ext/sparsity |  |  | S3D3_NONZERO_WITH_COUNT |
| 249 | 0xf9 | DMA_REMOTE_COPY_DESC_GEN | DMA remote copy desc gen. | ext/sparsity |  |  |  |
| 250 | 0xfa | DMA_REMOTE_COPY_DESC_TRIGGER | DMA remote copy desc trigger. | ext/sparsity |  |  |  |
| 255 | 0xff | INVALID | Invalid (sentinel). | ext/sparsity |  |  |  |

## Undocumented opcodes

77 opcodes with no oracle usage, no doc reference, and no struct layout:

- **activation**: 36 ACTIVATION_READ_ACCUMULATOR, 37 ACTIVATE2, 48 EXPONENTIAL
- **batch norm**: 97 BATCH_NORM_STATS2, 98 BATCH_NORM_AGGREGATE, 99 BATCH_NORM_GRAD_ACCUMULATE, 100 BATCH_NORM_PARAM_LOAD, 101 BATCH_NORM_BACK_PROP, 102 LOAD_PARAMETER_RAM, 103 POOL_BUFFER_LOAD
- **control**: 163 INSTRUCTION_FLUSH, 178 MOVE_SHAPE
- **dma**: 183 UCODE_CONFIG, 184 DMAMEMCPY, 188 RANGE_SELECT, 190 GET_SEQUENCE_BOUNDS, 191 SB2SB_COLLECTIVE
- **ext/sparsity**: 224 SPARSITY_COMPRESS, 225 SPARSITY_COMPRESS_TAG, 226 RAND2, 229 TENSOR_TENSOR_SCAN_ARITH, 230 TENSOR_SCALAR_CACHE_CUMULATIVE, 231 INDIRECT_COPY, 233 DVE_READ_INDICES, 234 SELECT_REDUCE, 235 HINT, 240 EXTENDED_INST, 249 DMA_REMOTE_COPY_DESC_GEN, 250 DMA_REMOTE_COPY_DESC_TRIGGER, 255 INVALID
- **misc compute**: 105 LOAD_MASK_SELECT, 106 STREAM_SHUFFLE, 108 MAX8, 109 MATCH_VALUE_LOAD, 110 FIND_INDEX8, 111 MATCH_REPLACE8, 112 TENSOR_SCALAR_IMM_LD_ARITH, 115 ROI_ALIGN, 116 TENSOR_SCALAR_ADDR, 119 RAND_GET_STATE, 120 RAND_SET_STATE, 124 CROSS_LANE_REDUCE_ARITH, 129 JPEG_DECODE, 130 TRANSPOSE_BATCH_NORM_STATS2, 131 TRANSPOSE_TENSOR_REDUCE_ARITH_OP, 132 TRANSPOSE_TENSOR_REDUCE_BITVEC_OP, 135 TENSOR_SCALAR_PTR_MULTI_DUAL_ARITH, 138 TENSOR_TENSOR_ADD_BF16, 139 TENSOR_TENSOR_MULT_BF16, 140 TENSOR_REDUCE_ADD_BF16, 141 TENSOR_REDUCE_MAX_BF16, 143 TENSOR_TENSOR_SUB_BF16, 146 TENSOR_SCALAR_AFFINE_SELECT, 147 TRANSPOSE_TENSOR_SCALAR_ARITH_OP, 148 BATCH_NORM_GRAD_ACCUMULATE2, 150 SORT, 153 CAST_PREDICATED, 154 TENSOR_SCALAR_CACHE_REDUCE, 155 DVE_READ_ACCUMULATOR, 156 TENSOR_REDUCE_RANGE_CHECK, 157 SCALAR_TENSOR_TENSOR_ARITH
- **pseudo**: 201 PSEUDO_READ_VAR_ADDR, 220 PSEUDO_GID_LOAD, 223 PSEUDO_INST
- **tensor arith/bitvec**: 68 TENSOR_SCALAR_PTR_ARITH_OP, 69 POOL, 70 COPY, 71 CAST, 75 REG_STORE, 76 REG_SHUFFLE, 77 RNG, 78 TENSOR_CUMULATIVE_ARITH_OP, 79 TENSOR_SCALAR_PTR_MULTI_ARITH, 88 MAX_POOL_SELECT, 89 TOP_K
- **weight/matmul**: 6 LDTAGS, 7 MATMUL_SPARSE

## Notes

- **255 INVALID** is a sentinel, not a real opcode (listed for completeness).
- **Value 0** is not in the enum (padding); enum starts at 1. Gaps (e.g. 128, 182, 192) are unassigned.
- **Struct column** shows the base name; real family in `tools/neff-isa-fields.json` is `{common|v2|v3|v4}.NEURON_ISA_TPB_{BASE}_STRUCT`. Mapping is heuristic (name-based); only confident matches kept, ambiguous families left unmapped.
- **v2-only opcodes** present in this enum: 8 (PE_MANAGE_SEED), 10 (MATMUL_MX), 212 (PSEUDO_DMA_DIRECT2D). `docs/neff-isa.md` also cites "128 RAND (v2)", but **128 is a gap in this libnrt enum** (RAND=118, RAND2=226) — that doc ref is stale/wrong for this build.
- **177 discrepancy**: `docs/neff-isa.md` calls opcode 177 "BRANCH_PREFETCH_HINT". This libnrt DWARF defines **177 = SET_ORDERING_MODE**, **181 = BRANCH_PREFETCH_HINT** (verified raw). The oracle streams use byte 177 as the stream prologue, consistent with SET_ORDERING_MODE; the doc label is off. Table follows DWARF.
- **204/205 discrepancy**: `docs/neff-isa.md` (line ~132) labels opcode 204 as "PSEUDO_TENSOR_STORE". This libnrt 2.33.10 DWARF defines **204 = PSEUDO_BRANCH_LABEL**, **205 = PSEUDO_TENSOR_STORE**, 206 = PSEUDO_TENSOR_LOAD (verified in raw DWARF, all CU copies). The oracle streams use byte 204 heavily as the stream terminator; the doc label appears to be an off-by-one error. This table follows the DWARF (authoritative).
- Descriptions are derived from opcode names + repo knowledge; DWARF carries name+value only.
- **op65 ALU code decoded** (2026-12-16): the op65 `op` field (u16 @ byte 14 of the
  64B `NEURON_ISA_TPB_S3S3D3_TT_STRUCT`, i.e. DVE0 @206 in the ew template A) is
  `0x8000 | NEURON_ISA_TPB_ALU_OP`. Full ALU enum from libnrt DWARF: 4 ADD, 5 SUBTRACT,
  6 MULT, 7 DIVIDE, 8 MAX, 9 MIN, 10/11/12 AND/OR/XOR, 29 RSQRT, 196/197/198 ADD/MULT/SUB_INT.
  Device bit-exact (trn1, f32, scale=1.0): **0x8004 ADD** y==a+b at n∈{1024,4096,8192};
  0x8005 SUB, 0x8008 MAX, 0x8009 MIN also bit-exact (n=4096). 0x8007 DIVIDE executes but
  returns 0 (divide operand staging differs — separate decode). Emitter:
  `tools/neuron_asm/dve_add.hpp` + `tools/dve_add_synth.py`.
