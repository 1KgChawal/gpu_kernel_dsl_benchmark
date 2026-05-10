
#define WP_TILE_BLOCK_DIM 256
#define WP_NO_CRT
#include "builtin.h"

// Map wp.breakpoint() to a device brkpt at the call site so cuda-gdb attributes the stop to the generated .cu line
#if defined(__CUDACC__) && !defined(_MSC_VER)
#define __debugbreak() __brkpt()
#endif

// avoid namespacing of float type for casting to float type, this is to avoid wp::float(x), which is not valid in C++
#define float(x) cast_float(x)
#define adj_float(x, adj_x, adj_ret) adj_cast_float(x, adj_x, adj_ret)

#define int(x) cast_int(x)
#define adj_int(x, adj_x, adj_ret) adj_cast_int(x, adj_x, adj_ret)

#define builtin_tid1d() wp::tid(_idx, dim)
#define builtin_tid2d(x, y) wp::tid(x, y, _idx, dim)
#define builtin_tid3d(x, y, z) wp::tid(x, y, z, _idx, dim)
#define builtin_tid4d(x, y, z, w) wp::tid(x, y, z, w, _idx, dim)

#define builtin_block_dim() wp::block_dim()



extern "C" __global__ void conv2d_kernel_3b9e82ce_cuda_kernel_forward(
    wp::launch_bounds_t dim,
    wp::array_t<wp::int32> var_img,
    wp::array_t<wp::int32> var_filt,
    wp::array_t<wp::int32> var_out,
    wp::int32 var_H,
    wp::int32 var_W,
    wp::int32 var_R,
    wp::int32 var_S)
{
    wp::tile_shared_storage_t tile_mem;

    for (size_t _idx = static_cast<size_t>(blockDim.x) * static_cast<size_t>(blockIdx.x) + static_cast<size_t>(threadIdx.x);
         _idx < dim.size;
         _idx += static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x))
    {
            // reset shared memory allocator
        wp::tile_shared_storage_t::init();

        //---------
        // primal vars
        wp::int32 var_0;
        const wp::int32 var_1 = 1024;
        wp::int32 var_2;
        const wp::int32 var_3 = 2;
        wp::int32 var_4;
        const wp::int32 var_5 = 1;
        wp::int32 var_6;
        wp::int32 var_7;
        wp::int32 var_8;
        wp::int32 var_9;
        wp::int32 var_10;
        const wp::int32 var_11 = 2;
        wp::int32 var_12;
        const wp::int32 var_13 = 2;
        wp::int32 var_14;
        wp::int32 var_15;
        const wp::int32 var_16 = 2048;
        wp::int32 var_17;
        const wp::int32 var_18 = 31;
        wp::int32 var_19;
        const wp::int32 var_20 = 5;
        wp::int32 var_21;
        wp::int32 var_22;
        const wp::int32 var_23 = 32;
        wp::int32 var_24;
        const wp::int32 var_25 = 32;
        wp::int32 var_26;
        wp::int32 var_27;
        wp::int32 var_28;
        wp::int32 var_29;
        wp::int32 var_30;
        bool var_31;
        wp::int32 var_32;
        wp::int32 var_33;
        wp::int32 var_34;
        wp::int32 var_35;
        wp::int32 var_36;
        const wp::int32 var_37 = 1;
        wp::int32 var_38;
        const wp::int32 var_39 = 2;
        wp::int32 var_40;
        const wp::int32 var_41 = 3;
        wp::int32 var_42;
        wp::int32 var_43;
        wp::int32 var_44;
        wp::int32 var_45;
        wp::int32 var_46;
        wp::int32 var_47;
        wp::int32 var_48;
        wp::int32 var_49;
        wp::int32 var_50;
        const wp::int32 var_51 = 0;
        bool var_52;
        bool var_53;
        const wp::int32 var_54 = 0;
        bool var_55;
        bool var_56;
        bool var_57;
        bool var_58;
        bool var_59;
        bool var_60;
        bool var_61;
        const wp::int32 var_62 = 0;
        wp::int32 var_63;
        const wp::int32 var_64 = 0;
        wp::int32 var_65;
        const wp::int32 var_66 = 0;
        wp::int32 var_67;
        const wp::int32 var_68 = 0;
        wp::int32 var_69;
        wp::range_t var_70;
        wp::int32 var_71;
        wp::int32 var_72;
        wp::int32 var_73;
        wp::int32 var_74;
        wp::int32 var_75;
        wp::int32 var_76;
        wp::int32 var_77;
        wp::int32 var_78;
        wp::int32 var_79;
        wp::range_t var_80;
        wp::int32 var_81;
        wp::int32 var_82;
        wp::int32 var_83;
        wp::int32 var_84;
        wp::int32 var_85;
        wp::int32 var_86;
        wp::int32 var_87;
        wp::int32 var_88;
        wp::int32 var_89;
        const wp::int32 var_90 = 0;
        bool var_91;
        bool var_92;
        const wp::int32 var_93 = 0;
        bool var_94;
        bool var_95;
        bool var_96;
        bool var_97;
        bool var_98;
        const wp::int32 var_99 = 0;
        bool var_100;
        bool var_101;
        const wp::int32 var_102 = 0;
        bool var_103;
        bool var_104;
        bool var_105;
        bool var_106;
        bool var_107;
        const wp::int32 var_108 = 0;
        bool var_109;
        bool var_110;
        const wp::int32 var_111 = 0;
        bool var_112;
        bool var_113;
        bool var_114;
        bool var_115;
        bool var_116;
        const wp::int32 var_117 = 0;
        bool var_118;
        bool var_119;
        const wp::int32 var_120 = 0;
        bool var_121;
        bool var_122;
        bool var_123;
        bool var_124;
        bool var_125;
        const wp::int32 var_126 = 0;
        const wp::int32 var_127 = 1;
        wp::int32 var_128;
        wp::int32 var_129;
        const wp::int32 var_130 = 0;
        const wp::int32 var_131 = 1;
        wp::int32 var_132;
        wp::int32 var_133;
        const wp::int32 var_134 = 0;
        const wp::int32 var_135 = 1;
        wp::int32 var_136;
        wp::int32 var_137;
        const wp::int32 var_138 = 0;
        const wp::int32 var_139 = 1;
        wp::int32 var_140;
        wp::int32 var_141;
        const wp::int32 var_142 = 0;
        const wp::int32 var_143 = 1;
        wp::int32 var_144;
        wp::int32 var_145;
        const wp::int32 var_146 = 0;
        const wp::int32 var_147 = 1;
        wp::int32 var_148;
        wp::int32 var_149;
        const wp::int32 var_150 = 0;
        const wp::int32 var_151 = 1;
        wp::int32 var_152;
        wp::int32 var_153;
        const wp::int32 var_154 = 0;
        const wp::int32 var_155 = 1;
        wp::int32 var_156;
        wp::int32 var_157;
        wp::int32* var_158;
        const wp::int32 var_159 = 0;
        wp::int32 var_160;
        wp::int32 var_161;
        wp::int32 var_162;
        wp::int32* var_163;
        const wp::int32 var_164 = 0;
        wp::int32 var_165;
        wp::int32 var_166;
        wp::int32 var_167;
        wp::int32* var_168;
        const wp::int32 var_169 = 0;
        wp::int32 var_170;
        wp::int32 var_171;
        wp::int32 var_172;
        wp::int32* var_173;
        const wp::int32 var_174 = 0;
        wp::int32 var_175;
        wp::int32 var_176;
        wp::int32 var_177;
        wp::int32* var_178;
        wp::int32 var_179;
        wp::int32 var_180;
        wp::int32 var_181;
        wp::int32 var_182;
        wp::int32 var_183;
        wp::int32 var_184;
        wp::int32 var_185;
        wp::int32 var_186;
        wp::int32 var_187;
        wp::int32 var_188;
        wp::int32 var_189;
        wp::int32 var_190;
        wp::int32 var_191;
        wp::int32 var_192;
        bool var_193;
        wp::vec_t<4, wp::int32> var_194;
        const wp::int32 var_195 = 0;
        wp::int32 var_196;
        const wp::int32 var_197 = 1;
        wp::int32 var_198;
        const wp::int32 var_199 = 2;
        wp::int32 var_200;
        const wp::int32 var_201 = 3;
        wp::int32 var_202;
        //---------
        // forward
        // def conv2d_kernel(                                                                     <L 16>
        // gtid = wp.tid()                                                                        <L 25>
        var_0 = builtin_tid1d();
        // tid = gtid % TILE_THREADS                                                              <L 26>
        var_2 = wp::mod(var_0, var_1);
        // num_block_0 = (H + TILE_Y - 1) // TILE_Y                                               <L 27>
        var_4 = wp::add(var_H, var_3);
        var_6 = wp::sub(var_4, var_5);
        var_7 = wp::floordiv(var_6, var_3);
        // pid = gtid // TILE_THREADS                                                             <L 28>
        var_8 = wp::floordiv(var_0, var_1);
        // pid_0 = pid % num_block_0                                                              <L 29>
        var_9 = wp::mod(var_8, var_7);
        // pid_1 = pid // num_block_0                                                             <L 30>
        var_10 = wp::floordiv(var_8, var_7);
        // HALO_Y = R // 2                                                                        <L 32>
        var_12 = wp::floordiv(var_R, var_11);
        // HALO_X = S // 2                                                                        <L 33>
        var_14 = wp::floordiv(var_S, var_13);
        // offset_y = pid_0 * TILE_Y                                                              <L 35>
        var_15 = wp::mul(var_9, var_3);
        // offset_x = pid_1 * TILE_X                                                              <L 36>
        var_17 = wp::mul(var_10, var_16);
        // lane = tid & 31                                                                        <L 38>
        var_19 = wp::bit_and(var_2, var_18);
        // warp_id = tid >> 5                                                                     <L 39>
        var_21 = wp::rshift(var_2, var_20);
        // outputs_per_tile = TILE_Y * TILE_X                                                     <L 41>
        var_22 = wp::mul(var_3, var_16);
        // outputs_per_warp = outputs_per_tile // 32                                              <L 42>
        var_24 = wp::floordiv(var_22, var_23);
        // outputs_per_lane = outputs_per_warp // 32                                              <L 43>
        var_26 = wp::floordiv(var_24, var_25);
        // base_flat = warp_id * outputs_per_warp + lane * outputs_per_lane                       <L 45>
        var_27 = wp::mul(var_21, var_24);
        var_28 = wp::mul(var_19, var_26);
        var_29 = wp::add(var_27, var_28);
        // flat_idx_0 = base_flat                                                                 <L 47>
        var_30 = wp::copy(var_29);
        // outBound_0 = flat_idx_0 >= outputs_per_tile                                            <L 49>
        var_31 = (var_30 >= var_22);
        // ty_0 = flat_idx_0 // TILE_X                                                            <L 51>
        var_32 = wp::floordiv(var_30, var_16);
        // ty_1 = ty_0                                                                            <L 52>
        var_33 = wp::copy(var_32);
        // ty_2 = ty_0                                                                            <L 53>
        var_34 = wp::copy(var_32);
        // ty_3 = ty_0                                                                            <L 54>
        var_35 = wp::copy(var_32);
        // tx_0 = flat_idx_0 % TILE_X                                                             <L 56>
        var_36 = wp::mod(var_30, var_16);
        // tx_1 = tx_0 + 1                                                                        <L 57>
        var_38 = wp::add(var_36, var_37);
        // tx_2 = tx_0 + 2                                                                        <L 58>
        var_40 = wp::add(var_36, var_39);
        // tx_3 = tx_0 + 3                                                                        <L 59>
        var_42 = wp::add(var_36, var_41);
        // y_0 = offset_y + ty_0                                                                  <L 61>
        var_43 = wp::add(var_15, var_32);
        // y_1 = offset_y + ty_1                                                                  <L 62>
        var_44 = wp::add(var_15, var_33);
        // y_2 = offset_y + ty_2                                                                  <L 63>
        var_45 = wp::add(var_15, var_34);
        // y_3 = offset_y + ty_3                                                                  <L 64>
        var_46 = wp::add(var_15, var_35);
        // x_0 = offset_x + tx_0                                                                  <L 66>
        var_47 = wp::add(var_17, var_36);
        // x_1 = offset_x + tx_1                                                                  <L 67>
        var_48 = wp::add(var_17, var_38);
        // x_2 = offset_x + tx_2                                                                  <L 68>
        var_49 = wp::add(var_17, var_40);
        // x_3 = offset_x + tx_3                                                                  <L 69>
        var_50 = wp::add(var_17, var_42);
        // invalid_0 = (y_0 < 0 or y_0 >= H or x_0 < 0 or x_0 >= W) or outBound_0                 <L 71>
        var_52 = (var_43 < var_51);
        var_53 = (var_43 >= var_H);
        var_55 = (var_47 < var_54);
        var_56 = (var_47 >= var_W);
        var_57 = var_52 || var_53 || var_55 || var_56;
        var_58 = var_57 || var_31;
        // invalid_1 = invalid_0                                                                  <L 72>
        var_59 = wp::copy(var_58);
        // invalid_2 = invalid_0                                                                  <L 73>
        var_60 = wp::copy(var_58);
        // invalid_3 = invalid_0                                                                  <L 74>
        var_61 = wp::copy(var_58);
        // acc_0 = wp.int32(0)                                                                    <L 76>
        var_63 = wp::int32(var_62);
        // acc_1 = wp.int32(0)                                                                    <L 77>
        var_65 = wp::int32(var_64);
        // acc_2 = wp.int32(0)                                                                    <L 78>
        var_67 = wp::int32(var_66);
        // acc_3 = wp.int32(0)                                                                    <L 79>
        var_69 = wp::int32(var_68);
        // for ry in range(R):                                                                    <L 81>
        var_70 = wp::range(var_R);
        start_for_0:;
            if (iter_cmp(var_70) == 0) goto end_for_0;
            var_71 = wp::iter_next(var_70);
            // sy_0 = y_0 + ry - HALO_Y                                                           <L 82>
            var_72 = wp::add(var_43, var_71);
            var_73 = wp::sub(var_72, var_12);
            // sy_1 = y_1 + ry - HALO_Y                                                           <L 83>
            var_74 = wp::add(var_44, var_71);
            var_75 = wp::sub(var_74, var_12);
            // sy_2 = y_2 + ry - HALO_Y                                                           <L 84>
            var_76 = wp::add(var_45, var_71);
            var_77 = wp::sub(var_76, var_12);
            // sy_3 = y_3 + ry - HALO_Y                                                           <L 85>
            var_78 = wp::add(var_46, var_71);
            var_79 = wp::sub(var_78, var_12);
            // for rx in range(S):                                                                <L 87>
            var_80 = wp::range(var_S);
            start_for_2:;
                if (iter_cmp(var_80) == 0) goto end_for_2;
                var_81 = wp::iter_next(var_80);
                // sx_0 = x_0 + rx - HALO_X                                                       <L 88>
                var_82 = wp::add(var_47, var_81);
                var_83 = wp::sub(var_82, var_14);
                // sx_1 = x_1 + rx - HALO_X                                                       <L 89>
                var_84 = wp::add(var_48, var_81);
                var_85 = wp::sub(var_84, var_14);
                // sx_2 = x_2 + rx - HALO_X                                                       <L 90>
                var_86 = wp::add(var_49, var_81);
                var_87 = wp::sub(var_86, var_14);
                // sx_3 = x_3 + rx - HALO_X                                                       <L 91>
                var_88 = wp::add(var_50, var_81);
                var_89 = wp::sub(var_88, var_14);
                // valid_0 = (sy_0 >= 0 and sy_0 < H and sx_0 >= 0 and sx_0 < W) and not invalid_0       <L 93>
                var_91 = (var_73 >= var_90);
                var_92 = (var_73 < var_H);
                var_94 = (var_83 >= var_93);
                var_95 = (var_83 < var_W);
                var_96 = var_91 && var_92 && var_94 && var_95;
                var_97 = wp::unot(var_58);
                var_98 = var_96 && var_97;
                // valid_1 = (sy_1 >= 0 and sy_1 < H and sx_1 >= 0 and sx_1 < W) and not invalid_1       <L 94>
                var_100 = (var_75 >= var_99);
                var_101 = (var_75 < var_H);
                var_103 = (var_85 >= var_102);
                var_104 = (var_85 < var_W);
                var_105 = var_100 && var_101 && var_103 && var_104;
                var_106 = wp::unot(var_59);
                var_107 = var_105 && var_106;
                // valid_2 = (sy_2 >= 0 and sy_2 < H and sx_2 >= 0 and sx_2 < W) and not invalid_2       <L 95>
                var_109 = (var_77 >= var_108);
                var_110 = (var_77 < var_H);
                var_112 = (var_87 >= var_111);
                var_113 = (var_87 < var_W);
                var_114 = var_109 && var_110 && var_112 && var_113;
                var_115 = wp::unot(var_60);
                var_116 = var_114 && var_115;
                // valid_3 = (sy_3 >= 0 and sy_3 < H and sx_3 >= 0 and sx_3 < W) and not invalid_3       <L 96>
                var_118 = (var_79 >= var_117);
                var_119 = (var_79 < var_H);
                var_121 = (var_89 >= var_120);
                var_122 = (var_89 < var_W);
                var_123 = var_118 && var_119 && var_121 && var_122;
                var_124 = wp::unot(var_61);
                var_125 = var_123 && var_124;
                // idxc_0_y, idxc_0_x = wp.clamp(sy_0, 0, H-1), wp.clamp(sx_0, 0, W-1)            <L 98>
                var_128 = wp::sub(var_H, var_127);
                var_129 = wp::clamp(var_73, var_126, var_128);
                var_132 = wp::sub(var_W, var_131);
                var_133 = wp::clamp(var_83, var_130, var_132);
                // idxc_1_y, idxc_1_x = wp.clamp(sy_1, 0, H-1), wp.clamp(sx_1, 0, W-1)            <L 99>
                var_136 = wp::sub(var_H, var_135);
                var_137 = wp::clamp(var_75, var_134, var_136);
                var_140 = wp::sub(var_W, var_139);
                var_141 = wp::clamp(var_85, var_138, var_140);
                // idxc_2_y, idxc_2_x = wp.clamp(sy_2, 0, H-1), wp.clamp(sx_2, 0, W-1)            <L 100>
                var_144 = wp::sub(var_H, var_143);
                var_145 = wp::clamp(var_77, var_142, var_144);
                var_148 = wp::sub(var_W, var_147);
                var_149 = wp::clamp(var_87, var_146, var_148);
                // idxc_3_y, idxc_3_x = wp.clamp(sy_3, 0, H-1), wp.clamp(sx_3, 0, W-1)            <L 101>
                var_152 = wp::sub(var_H, var_151);
                var_153 = wp::clamp(var_79, var_150, var_152);
                var_156 = wp::sub(var_W, var_155);
                var_157 = wp::clamp(var_89, var_154, var_156);
                // pix_0 = wp.where(valid_0, img[idxc_0_y, idxc_0_x], wp.int32(0))                <L 103>
                var_158 = wp::address(var_img, var_129, var_133);
                var_160 = wp::int32(var_159);
                var_162 = wp::load(var_158);
                var_161 = wp::where(var_98, var_162, var_160);
                // pix_1 = wp.where(valid_1, img[idxc_1_y, idxc_1_x], wp.int32(0))                <L 104>
                var_163 = wp::address(var_img, var_137, var_141);
                var_165 = wp::int32(var_164);
                var_167 = wp::load(var_163);
                var_166 = wp::where(var_107, var_167, var_165);
                // pix_2 = wp.where(valid_2, img[idxc_2_y, idxc_2_x], wp.int32(0))                <L 105>
                var_168 = wp::address(var_img, var_145, var_149);
                var_170 = wp::int32(var_169);
                var_172 = wp::load(var_168);
                var_171 = wp::where(var_116, var_172, var_170);
                // pix_3 = wp.where(valid_3, img[idxc_3_y, idxc_3_x], wp.int32(0))                <L 106>
                var_173 = wp::address(var_img, var_153, var_157);
                var_175 = wp::int32(var_174);
                var_177 = wp::load(var_173);
                var_176 = wp::where(var_125, var_177, var_175);
                // f = filt[ry, rx]                                                               <L 108>
                var_178 = wp::address(var_filt, var_71, var_81);
                var_180 = wp::load(var_178);
                var_179 = wp::copy(var_180);
                // acc_0 += pix_0 * f                                                             <L 110>
                var_181 = wp::mul(var_161, var_179);
                var_182 = wp::mul(var_161, var_179);
                var_183 = wp::add(var_63, var_182);
                // acc_1 += pix_1 * f                                                             <L 111>
                var_184 = wp::mul(var_166, var_179);
                var_185 = wp::mul(var_166, var_179);
                var_186 = wp::add(var_65, var_185);
                // acc_2 += pix_2 * f                                                             <L 112>
                var_187 = wp::mul(var_171, var_179);
                var_188 = wp::mul(var_171, var_179);
                var_189 = wp::add(var_67, var_188);
                // acc_3 += pix_3 * f                                                             <L 113>
                var_190 = wp::mul(var_176, var_179);
                var_191 = wp::mul(var_176, var_179);
                var_192 = wp::add(var_69, var_191);
                wp::assign(var_63, var_183);
                wp::assign(var_65, var_186);
                wp::assign(var_67, var_189);
                wp::assign(var_69, var_192);
                goto start_for_2;
            end_for_2:;
            goto start_for_0;
        end_for_0:;
        // if not invalid_0:                                                                      <L 115>
        var_193 = wp::unot(var_58);
        if (var_193) {
            // v = wp.vec4i(acc_0, acc_1, acc_2, acc_3)                                           <L 116>
            var_194 = wp::vec_t<4, wp::int32>(var_63, var_65, var_67, var_69);
            // out[y_0, x_0] = v.x                                                                <L 117>
            var_196 = wp::extract(var_194, var_195);
            wp::array_store(var_out, var_43, var_47, var_196);
            // out[y_1, x_1] = v.y                                                                <L 118>
            var_198 = wp::extract(var_194, var_197);
            wp::array_store(var_out, var_44, var_48, var_198);
            // out[y_2, x_2] = v.z                                                                <L 119>
            var_200 = wp::extract(var_194, var_199);
            wp::array_store(var_out, var_45, var_49, var_200);
            // out[y_3, x_3] = v.w                                                                <L 120>
            var_202 = wp::extract(var_194, var_201);
            wp::array_store(var_out, var_46, var_50, var_202);
        }
    }
}



extern "C" __global__ void conv2d_kernel_3b9e82ce_cuda_kernel_backward(
    wp::launch_bounds_t dim,
    wp::array_t<wp::int32> var_img,
    wp::array_t<wp::int32> var_filt,
    wp::array_t<wp::int32> var_out,
    wp::int32 var_H,
    wp::int32 var_W,
    wp::int32 var_R,
    wp::int32 var_S,
    wp::array_t<wp::int32> adj_img,
    wp::array_t<wp::int32> adj_filt,
    wp::array_t<wp::int32> adj_out,
    wp::int32 adj_H,
    wp::int32 adj_W,
    wp::int32 adj_R,
    wp::int32 adj_S)
{
    wp::tile_shared_storage_t tile_mem;

    for (size_t _idx = static_cast<size_t>(blockDim.x) * static_cast<size_t>(blockIdx.x) + static_cast<size_t>(threadIdx.x);
         _idx < dim.size;
         _idx += static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x))
    {
            // reset shared memory allocator
        wp::tile_shared_storage_t::init();

        //---------
        // primal vars
        wp::int32 var_0;
        const wp::int32 var_1 = 1024;
        wp::int32 var_2;
        const wp::int32 var_3 = 2;
        wp::int32 var_4;
        const wp::int32 var_5 = 1;
        wp::int32 var_6;
        wp::int32 var_7;
        wp::int32 var_8;
        wp::int32 var_9;
        wp::int32 var_10;
        const wp::int32 var_11 = 2;
        wp::int32 var_12;
        const wp::int32 var_13 = 2;
        wp::int32 var_14;
        wp::int32 var_15;
        const wp::int32 var_16 = 2048;
        wp::int32 var_17;
        const wp::int32 var_18 = 31;
        wp::int32 var_19;
        const wp::int32 var_20 = 5;
        wp::int32 var_21;
        wp::int32 var_22;
        const wp::int32 var_23 = 32;
        wp::int32 var_24;
        const wp::int32 var_25 = 32;
        wp::int32 var_26;
        wp::int32 var_27;
        wp::int32 var_28;
        wp::int32 var_29;
        wp::int32 var_30;
        bool var_31;
        wp::int32 var_32;
        wp::int32 var_33;
        wp::int32 var_34;
        wp::int32 var_35;
        wp::int32 var_36;
        const wp::int32 var_37 = 1;
        wp::int32 var_38;
        const wp::int32 var_39 = 2;
        wp::int32 var_40;
        const wp::int32 var_41 = 3;
        wp::int32 var_42;
        wp::int32 var_43;
        wp::int32 var_44;
        wp::int32 var_45;
        wp::int32 var_46;
        wp::int32 var_47;
        wp::int32 var_48;
        wp::int32 var_49;
        wp::int32 var_50;
        const wp::int32 var_51 = 0;
        bool var_52;
        bool var_53;
        const wp::int32 var_54 = 0;
        bool var_55;
        bool var_56;
        bool var_57;
        bool var_58;
        bool var_59;
        bool var_60;
        bool var_61;
        const wp::int32 var_62 = 0;
        wp::int32 var_63;
        const wp::int32 var_64 = 0;
        wp::int32 var_65;
        const wp::int32 var_66 = 0;
        wp::int32 var_67;
        const wp::int32 var_68 = 0;
        wp::int32 var_69;
        wp::range_t var_70;
        wp::int32 var_71;
        wp::int32 var_72;
        wp::int32 var_73;
        wp::int32 var_74;
        wp::int32 var_75;
        wp::int32 var_76;
        wp::int32 var_77;
        wp::int32 var_78;
        wp::int32 var_79;
        wp::range_t var_80;
        wp::int32 var_81;
        wp::int32 var_82;
        wp::int32 var_83;
        wp::int32 var_84;
        wp::int32 var_85;
        wp::int32 var_86;
        wp::int32 var_87;
        wp::int32 var_88;
        wp::int32 var_89;
        const wp::int32 var_90 = 0;
        bool var_91;
        bool var_92;
        const wp::int32 var_93 = 0;
        bool var_94;
        bool var_95;
        bool var_96;
        bool var_97;
        bool var_98;
        const wp::int32 var_99 = 0;
        bool var_100;
        bool var_101;
        const wp::int32 var_102 = 0;
        bool var_103;
        bool var_104;
        bool var_105;
        bool var_106;
        bool var_107;
        const wp::int32 var_108 = 0;
        bool var_109;
        bool var_110;
        const wp::int32 var_111 = 0;
        bool var_112;
        bool var_113;
        bool var_114;
        bool var_115;
        bool var_116;
        const wp::int32 var_117 = 0;
        bool var_118;
        bool var_119;
        const wp::int32 var_120 = 0;
        bool var_121;
        bool var_122;
        bool var_123;
        bool var_124;
        bool var_125;
        const wp::int32 var_126 = 0;
        const wp::int32 var_127 = 1;
        wp::int32 var_128;
        wp::int32 var_129;
        const wp::int32 var_130 = 0;
        const wp::int32 var_131 = 1;
        wp::int32 var_132;
        wp::int32 var_133;
        const wp::int32 var_134 = 0;
        const wp::int32 var_135 = 1;
        wp::int32 var_136;
        wp::int32 var_137;
        const wp::int32 var_138 = 0;
        const wp::int32 var_139 = 1;
        wp::int32 var_140;
        wp::int32 var_141;
        const wp::int32 var_142 = 0;
        const wp::int32 var_143 = 1;
        wp::int32 var_144;
        wp::int32 var_145;
        const wp::int32 var_146 = 0;
        const wp::int32 var_147 = 1;
        wp::int32 var_148;
        wp::int32 var_149;
        const wp::int32 var_150 = 0;
        const wp::int32 var_151 = 1;
        wp::int32 var_152;
        wp::int32 var_153;
        const wp::int32 var_154 = 0;
        const wp::int32 var_155 = 1;
        wp::int32 var_156;
        wp::int32 var_157;
        wp::int32* var_158;
        const wp::int32 var_159 = 0;
        wp::int32 var_160;
        wp::int32 var_161;
        wp::int32 var_162;
        wp::int32* var_163;
        const wp::int32 var_164 = 0;
        wp::int32 var_165;
        wp::int32 var_166;
        wp::int32 var_167;
        wp::int32* var_168;
        const wp::int32 var_169 = 0;
        wp::int32 var_170;
        wp::int32 var_171;
        wp::int32 var_172;
        wp::int32* var_173;
        const wp::int32 var_174 = 0;
        wp::int32 var_175;
        wp::int32 var_176;
        wp::int32 var_177;
        wp::int32* var_178;
        wp::int32 var_179;
        wp::int32 var_180;
        wp::int32 var_181;
        wp::int32 var_182;
        wp::int32 var_183;
        wp::int32 var_184;
        wp::int32 var_185;
        wp::int32 var_186;
        wp::int32 var_187;
        wp::int32 var_188;
        wp::int32 var_189;
        wp::int32 var_190;
        wp::int32 var_191;
        wp::int32 var_192;
        bool var_193;
        wp::vec_t<4, wp::int32> var_194;
        const wp::int32 var_195 = 0;
        wp::int32 var_196;
        const wp::int32 var_197 = 1;
        wp::int32 var_198;
        const wp::int32 var_199 = 2;
        wp::int32 var_200;
        const wp::int32 var_201 = 3;
        wp::int32 var_202;
        //---------
        // dual vars
        wp::int32 adj_0 = {};
        wp::int32 adj_1 = {};
        wp::int32 adj_2 = {};
        wp::int32 adj_3 = {};
        wp::int32 adj_4 = {};
        wp::int32 adj_5 = {};
        wp::int32 adj_6 = {};
        wp::int32 adj_7 = {};
        wp::int32 adj_8 = {};
        wp::int32 adj_9 = {};
        wp::int32 adj_10 = {};
        wp::int32 adj_11 = {};
        wp::int32 adj_12 = {};
        wp::int32 adj_13 = {};
        wp::int32 adj_14 = {};
        wp::int32 adj_15 = {};
        wp::int32 adj_16 = {};
        wp::int32 adj_17 = {};
        wp::int32 adj_18 = {};
        wp::int32 adj_19 = {};
        wp::int32 adj_20 = {};
        wp::int32 adj_21 = {};
        wp::int32 adj_22 = {};
        wp::int32 adj_23 = {};
        wp::int32 adj_24 = {};
        wp::int32 adj_25 = {};
        wp::int32 adj_26 = {};
        wp::int32 adj_27 = {};
        wp::int32 adj_28 = {};
        wp::int32 adj_29 = {};
        wp::int32 adj_30 = {};
        bool adj_31 = {};
        wp::int32 adj_32 = {};
        wp::int32 adj_33 = {};
        wp::int32 adj_34 = {};
        wp::int32 adj_35 = {};
        wp::int32 adj_36 = {};
        wp::int32 adj_37 = {};
        wp::int32 adj_38 = {};
        wp::int32 adj_39 = {};
        wp::int32 adj_40 = {};
        wp::int32 adj_41 = {};
        wp::int32 adj_42 = {};
        wp::int32 adj_43 = {};
        wp::int32 adj_44 = {};
        wp::int32 adj_45 = {};
        wp::int32 adj_46 = {};
        wp::int32 adj_47 = {};
        wp::int32 adj_48 = {};
        wp::int32 adj_49 = {};
        wp::int32 adj_50 = {};
        wp::int32 adj_51 = {};
        bool adj_52 = {};
        bool adj_53 = {};
        wp::int32 adj_54 = {};
        bool adj_55 = {};
        bool adj_56 = {};
        bool adj_57 = {};
        bool adj_58 = {};
        bool adj_59 = {};
        bool adj_60 = {};
        bool adj_61 = {};
        wp::int32 adj_62 = {};
        wp::int32 adj_63 = {};
        wp::int32 adj_64 = {};
        wp::int32 adj_65 = {};
        wp::int32 adj_66 = {};
        wp::int32 adj_67 = {};
        wp::int32 adj_68 = {};
        wp::int32 adj_69 = {};
        wp::range_t adj_70 = {};
        wp::int32 adj_71 = {};
        wp::int32 adj_72 = {};
        wp::int32 adj_73 = {};
        wp::int32 adj_74 = {};
        wp::int32 adj_75 = {};
        wp::int32 adj_76 = {};
        wp::int32 adj_77 = {};
        wp::int32 adj_78 = {};
        wp::int32 adj_79 = {};
        wp::range_t adj_80 = {};
        wp::int32 adj_81 = {};
        wp::int32 adj_82 = {};
        wp::int32 adj_83 = {};
        wp::int32 adj_84 = {};
        wp::int32 adj_85 = {};
        wp::int32 adj_86 = {};
        wp::int32 adj_87 = {};
        wp::int32 adj_88 = {};
        wp::int32 adj_89 = {};
        wp::int32 adj_90 = {};
        bool adj_91 = {};
        bool adj_92 = {};
        wp::int32 adj_93 = {};
        bool adj_94 = {};
        bool adj_95 = {};
        bool adj_96 = {};
        bool adj_97 = {};
        bool adj_98 = {};
        wp::int32 adj_99 = {};
        bool adj_100 = {};
        bool adj_101 = {};
        wp::int32 adj_102 = {};
        bool adj_103 = {};
        bool adj_104 = {};
        bool adj_105 = {};
        bool adj_106 = {};
        bool adj_107 = {};
        wp::int32 adj_108 = {};
        bool adj_109 = {};
        bool adj_110 = {};
        wp::int32 adj_111 = {};
        bool adj_112 = {};
        bool adj_113 = {};
        bool adj_114 = {};
        bool adj_115 = {};
        bool adj_116 = {};
        wp::int32 adj_117 = {};
        bool adj_118 = {};
        bool adj_119 = {};
        wp::int32 adj_120 = {};
        bool adj_121 = {};
        bool adj_122 = {};
        bool adj_123 = {};
        bool adj_124 = {};
        bool adj_125 = {};
        wp::int32 adj_126 = {};
        wp::int32 adj_127 = {};
        wp::int32 adj_128 = {};
        wp::int32 adj_129 = {};
        wp::int32 adj_130 = {};
        wp::int32 adj_131 = {};
        wp::int32 adj_132 = {};
        wp::int32 adj_133 = {};
        wp::int32 adj_134 = {};
        wp::int32 adj_135 = {};
        wp::int32 adj_136 = {};
        wp::int32 adj_137 = {};
        wp::int32 adj_138 = {};
        wp::int32 adj_139 = {};
        wp::int32 adj_140 = {};
        wp::int32 adj_141 = {};
        wp::int32 adj_142 = {};
        wp::int32 adj_143 = {};
        wp::int32 adj_144 = {};
        wp::int32 adj_145 = {};
        wp::int32 adj_146 = {};
        wp::int32 adj_147 = {};
        wp::int32 adj_148 = {};
        wp::int32 adj_149 = {};
        wp::int32 adj_150 = {};
        wp::int32 adj_151 = {};
        wp::int32 adj_152 = {};
        wp::int32 adj_153 = {};
        wp::int32 adj_154 = {};
        wp::int32 adj_155 = {};
        wp::int32 adj_156 = {};
        wp::int32 adj_157 = {};
        wp::int32 adj_158 = {};
        wp::int32 adj_159 = {};
        wp::int32 adj_160 = {};
        wp::int32 adj_161 = {};
        wp::int32 adj_162 = {};
        wp::int32 adj_163 = {};
        wp::int32 adj_164 = {};
        wp::int32 adj_165 = {};
        wp::int32 adj_166 = {};
        wp::int32 adj_167 = {};
        wp::int32 adj_168 = {};
        wp::int32 adj_169 = {};
        wp::int32 adj_170 = {};
        wp::int32 adj_171 = {};
        wp::int32 adj_172 = {};
        wp::int32 adj_173 = {};
        wp::int32 adj_174 = {};
        wp::int32 adj_175 = {};
        wp::int32 adj_176 = {};
        wp::int32 adj_177 = {};
        wp::int32 adj_178 = {};
        wp::int32 adj_179 = {};
        wp::int32 adj_180 = {};
        wp::int32 adj_181 = {};
        wp::int32 adj_182 = {};
        wp::int32 adj_183 = {};
        wp::int32 adj_184 = {};
        wp::int32 adj_185 = {};
        wp::int32 adj_186 = {};
        wp::int32 adj_187 = {};
        wp::int32 adj_188 = {};
        wp::int32 adj_189 = {};
        wp::int32 adj_190 = {};
        wp::int32 adj_191 = {};
        wp::int32 adj_192 = {};
        bool adj_193 = {};
        wp::vec_t<4, wp::int32> adj_194 = {};
        wp::int32 adj_195 = {};
        wp::int32 adj_196 = {};
        wp::int32 adj_197 = {};
        wp::int32 adj_198 = {};
        wp::int32 adj_199 = {};
        wp::int32 adj_200 = {};
        wp::int32 adj_201 = {};
        wp::int32 adj_202 = {};
        //---------
        // forward
        // def conv2d_kernel(                                                                     <L 16>
        // gtid = wp.tid()                                                                        <L 25>
        var_0 = builtin_tid1d();
        // tid = gtid % TILE_THREADS                                                              <L 26>
        var_2 = wp::mod(var_0, var_1);
        // num_block_0 = (H + TILE_Y - 1) // TILE_Y                                               <L 27>
        var_4 = wp::add(var_H, var_3);
        var_6 = wp::sub(var_4, var_5);
        var_7 = wp::floordiv(var_6, var_3);
        // pid = gtid // TILE_THREADS                                                             <L 28>
        var_8 = wp::floordiv(var_0, var_1);
        // pid_0 = pid % num_block_0                                                              <L 29>
        var_9 = wp::mod(var_8, var_7);
        // pid_1 = pid // num_block_0                                                             <L 30>
        var_10 = wp::floordiv(var_8, var_7);
        // HALO_Y = R // 2                                                                        <L 32>
        var_12 = wp::floordiv(var_R, var_11);
        // HALO_X = S // 2                                                                        <L 33>
        var_14 = wp::floordiv(var_S, var_13);
        // offset_y = pid_0 * TILE_Y                                                              <L 35>
        var_15 = wp::mul(var_9, var_3);
        // offset_x = pid_1 * TILE_X                                                              <L 36>
        var_17 = wp::mul(var_10, var_16);
        // lane = tid & 31                                                                        <L 38>
        var_19 = wp::bit_and(var_2, var_18);
        // warp_id = tid >> 5                                                                     <L 39>
        var_21 = wp::rshift(var_2, var_20);
        // outputs_per_tile = TILE_Y * TILE_X                                                     <L 41>
        var_22 = wp::mul(var_3, var_16);
        // outputs_per_warp = outputs_per_tile // 32                                              <L 42>
        var_24 = wp::floordiv(var_22, var_23);
        // outputs_per_lane = outputs_per_warp // 32                                              <L 43>
        var_26 = wp::floordiv(var_24, var_25);
        // base_flat = warp_id * outputs_per_warp + lane * outputs_per_lane                       <L 45>
        var_27 = wp::mul(var_21, var_24);
        var_28 = wp::mul(var_19, var_26);
        var_29 = wp::add(var_27, var_28);
        // flat_idx_0 = base_flat                                                                 <L 47>
        var_30 = wp::copy(var_29);
        // outBound_0 = flat_idx_0 >= outputs_per_tile                                            <L 49>
        var_31 = (var_30 >= var_22);
        // ty_0 = flat_idx_0 // TILE_X                                                            <L 51>
        var_32 = wp::floordiv(var_30, var_16);
        // ty_1 = ty_0                                                                            <L 52>
        var_33 = wp::copy(var_32);
        // ty_2 = ty_0                                                                            <L 53>
        var_34 = wp::copy(var_32);
        // ty_3 = ty_0                                                                            <L 54>
        var_35 = wp::copy(var_32);
        // tx_0 = flat_idx_0 % TILE_X                                                             <L 56>
        var_36 = wp::mod(var_30, var_16);
        // tx_1 = tx_0 + 1                                                                        <L 57>
        var_38 = wp::add(var_36, var_37);
        // tx_2 = tx_0 + 2                                                                        <L 58>
        var_40 = wp::add(var_36, var_39);
        // tx_3 = tx_0 + 3                                                                        <L 59>
        var_42 = wp::add(var_36, var_41);
        // y_0 = offset_y + ty_0                                                                  <L 61>
        var_43 = wp::add(var_15, var_32);
        // y_1 = offset_y + ty_1                                                                  <L 62>
        var_44 = wp::add(var_15, var_33);
        // y_2 = offset_y + ty_2                                                                  <L 63>
        var_45 = wp::add(var_15, var_34);
        // y_3 = offset_y + ty_3                                                                  <L 64>
        var_46 = wp::add(var_15, var_35);
        // x_0 = offset_x + tx_0                                                                  <L 66>
        var_47 = wp::add(var_17, var_36);
        // x_1 = offset_x + tx_1                                                                  <L 67>
        var_48 = wp::add(var_17, var_38);
        // x_2 = offset_x + tx_2                                                                  <L 68>
        var_49 = wp::add(var_17, var_40);
        // x_3 = offset_x + tx_3                                                                  <L 69>
        var_50 = wp::add(var_17, var_42);
        // invalid_0 = (y_0 < 0 or y_0 >= H or x_0 < 0 or x_0 >= W) or outBound_0                 <L 71>
        var_52 = (var_43 < var_51);
        var_53 = (var_43 >= var_H);
        var_55 = (var_47 < var_54);
        var_56 = (var_47 >= var_W);
        var_57 = var_52 || var_53 || var_55 || var_56;
        var_58 = var_57 || var_31;
        // invalid_1 = invalid_0                                                                  <L 72>
        var_59 = wp::copy(var_58);
        // invalid_2 = invalid_0                                                                  <L 73>
        var_60 = wp::copy(var_58);
        // invalid_3 = invalid_0                                                                  <L 74>
        var_61 = wp::copy(var_58);
        // acc_0 = wp.int32(0)                                                                    <L 76>
        var_63 = wp::int32(var_62);
        // acc_1 = wp.int32(0)                                                                    <L 77>
        var_65 = wp::int32(var_64);
        // acc_2 = wp.int32(0)                                                                    <L 78>
        var_67 = wp::int32(var_66);
        // acc_3 = wp.int32(0)                                                                    <L 79>
        var_69 = wp::int32(var_68);
        // for ry in range(R):                                                                    <L 81>
        var_70 = wp::range(var_R);
        // if not invalid_0:                                                                      <L 115>
        var_193 = wp::unot(var_58);
        if (var_193) {
            // v = wp.vec4i(acc_0, acc_1, acc_2, acc_3)                                           <L 116>
            var_194 = wp::vec_t<4, wp::int32>(var_63, var_65, var_67, var_69);
            // out[y_0, x_0] = v.x                                                                <L 117>
            var_196 = wp::extract(var_194, var_195);
            // wp::array_store(var_out, var_43, var_47, var_196);
            // out[y_1, x_1] = v.y                                                                <L 118>
            var_198 = wp::extract(var_194, var_197);
            // wp::array_store(var_out, var_44, var_48, var_198);
            // out[y_2, x_2] = v.z                                                                <L 119>
            var_200 = wp::extract(var_194, var_199);
            // wp::array_store(var_out, var_45, var_49, var_200);
            // out[y_3, x_3] = v.w                                                                <L 120>
            var_202 = wp::extract(var_194, var_201);
            // wp::array_store(var_out, var_46, var_50, var_202);
        }
        //---------
        // reverse
        if (var_193) {
            wp::adj_array_store(var_out, var_46, var_50, var_202, adj_out, adj_46, adj_50, adj_202);
            wp::adj_extract(var_194, var_201, adj_194, adj_201, adj_202);
            // adj: out[y_3, x_3] = v.w                                                           <L 120>
            wp::adj_array_store(var_out, var_45, var_49, var_200, adj_out, adj_45, adj_49, adj_200);
            wp::adj_extract(var_194, var_199, adj_194, adj_199, adj_200);
            // adj: out[y_2, x_2] = v.z                                                           <L 119>
            wp::adj_array_store(var_out, var_44, var_48, var_198, adj_out, adj_44, adj_48, adj_198);
            wp::adj_extract(var_194, var_197, adj_194, adj_197, adj_198);
            // adj: out[y_1, x_1] = v.y                                                           <L 118>
            wp::adj_array_store(var_out, var_43, var_47, var_196, adj_out, adj_43, adj_47, adj_196);
            wp::adj_extract(var_194, var_195, adj_194, adj_195, adj_196);
            // adj: out[y_0, x_0] = v.x                                                           <L 117>
            wp::adj_vec_t(var_63, var_65, var_67, var_69, adj_63, adj_65, adj_67, adj_69, adj_194);
            // adj: v = wp.vec4i(acc_0, acc_1, acc_2, acc_3)                                      <L 116>
        }
        // adj: if not invalid_0:                                                                 <L 115>
        var_70 = wp::iter_reverse(var_70);
        start_for_0:;
            if (iter_cmp(var_70) == 0) goto end_for_0;
            var_71 = wp::iter_next(var_70);
        	adj_72 = {};
        	adj_73 = {};
        	adj_74 = {};
        	adj_75 = {};
        	adj_76 = {};
        	adj_77 = {};
        	adj_78 = {};
        	adj_79 = {};
        	adj_80 = {};
            // sy_0 = y_0 + ry - HALO_Y                                                           <L 82>
            var_72 = wp::add(var_43, var_71);
            var_73 = wp::sub(var_72, var_12);
            // sy_1 = y_1 + ry - HALO_Y                                                           <L 83>
            var_74 = wp::add(var_44, var_71);
            var_75 = wp::sub(var_74, var_12);
            // sy_2 = y_2 + ry - HALO_Y                                                           <L 84>
            var_76 = wp::add(var_45, var_71);
            var_77 = wp::sub(var_76, var_12);
            // sy_3 = y_3 + ry - HALO_Y                                                           <L 85>
            var_78 = wp::add(var_46, var_71);
            var_79 = wp::sub(var_78, var_12);
            // for rx in range(S):                                                                <L 87>
            var_80 = wp::range(var_S);
            var_80 = wp::iter_reverse(var_80);
            start_for_2:;
                if (iter_cmp(var_80) == 0) goto end_for_2;
                var_81 = wp::iter_next(var_80);
            	adj_82 = {};
            	adj_83 = {};
            	adj_84 = {};
            	adj_85 = {};
            	adj_86 = {};
            	adj_87 = {};
            	adj_88 = {};
            	adj_89 = {};
            	adj_90 = {};
            	adj_91 = {};
            	adj_92 = {};
            	adj_93 = {};
            	adj_94 = {};
            	adj_95 = {};
            	adj_96 = {};
            	adj_97 = {};
            	adj_98 = {};
            	adj_99 = {};
            	adj_100 = {};
            	adj_101 = {};
            	adj_102 = {};
            	adj_103 = {};
            	adj_104 = {};
            	adj_105 = {};
            	adj_106 = {};
            	adj_107 = {};
            	adj_108 = {};
            	adj_109 = {};
            	adj_110 = {};
            	adj_111 = {};
            	adj_112 = {};
            	adj_113 = {};
            	adj_114 = {};
            	adj_115 = {};
            	adj_116 = {};
            	adj_117 = {};
            	adj_118 = {};
            	adj_119 = {};
            	adj_120 = {};
            	adj_121 = {};
            	adj_122 = {};
            	adj_123 = {};
            	adj_124 = {};
            	adj_125 = {};
            	adj_126 = {};
            	adj_127 = {};
            	adj_128 = {};
            	adj_129 = {};
            	adj_130 = {};
            	adj_131 = {};
            	adj_132 = {};
            	adj_133 = {};
            	adj_134 = {};
            	adj_135 = {};
            	adj_136 = {};
            	adj_137 = {};
            	adj_138 = {};
            	adj_139 = {};
            	adj_140 = {};
            	adj_141 = {};
            	adj_142 = {};
            	adj_143 = {};
            	adj_144 = {};
            	adj_145 = {};
            	adj_146 = {};
            	adj_147 = {};
            	adj_148 = {};
            	adj_149 = {};
            	adj_150 = {};
            	adj_151 = {};
            	adj_152 = {};
            	adj_153 = {};
            	adj_154 = {};
            	adj_155 = {};
            	adj_156 = {};
            	adj_157 = {};
            	adj_158 = {};
            	adj_159 = {};
            	adj_160 = {};
            	adj_161 = {};
            	adj_162 = {};
            	adj_163 = {};
            	adj_164 = {};
            	adj_165 = {};
            	adj_166 = {};
            	adj_167 = {};
            	adj_168 = {};
            	adj_169 = {};
            	adj_170 = {};
            	adj_171 = {};
            	adj_172 = {};
            	adj_173 = {};
            	adj_174 = {};
            	adj_175 = {};
            	adj_176 = {};
            	adj_177 = {};
            	adj_178 = {};
            	adj_179 = {};
            	adj_180 = {};
            	adj_181 = {};
            	adj_182 = {};
            	adj_183 = {};
            	adj_184 = {};
            	adj_185 = {};
            	adj_186 = {};
            	adj_187 = {};
            	adj_188 = {};
            	adj_189 = {};
            	adj_190 = {};
            	adj_191 = {};
            	adj_192 = {};
                // sx_0 = x_0 + rx - HALO_X                                                       <L 88>
                var_82 = wp::add(var_47, var_81);
                var_83 = wp::sub(var_82, var_14);
                // sx_1 = x_1 + rx - HALO_X                                                       <L 89>
                var_84 = wp::add(var_48, var_81);
                var_85 = wp::sub(var_84, var_14);
                // sx_2 = x_2 + rx - HALO_X                                                       <L 90>
                var_86 = wp::add(var_49, var_81);
                var_87 = wp::sub(var_86, var_14);
                // sx_3 = x_3 + rx - HALO_X                                                       <L 91>
                var_88 = wp::add(var_50, var_81);
                var_89 = wp::sub(var_88, var_14);
                // valid_0 = (sy_0 >= 0 and sy_0 < H and sx_0 >= 0 and sx_0 < W) and not invalid_0       <L 93>
                var_91 = (var_73 >= var_90);
                var_92 = (var_73 < var_H);
                var_94 = (var_83 >= var_93);
                var_95 = (var_83 < var_W);
                var_96 = var_91 && var_92 && var_94 && var_95;
                var_97 = wp::unot(var_58);
                var_98 = var_96 && var_97;
                // valid_1 = (sy_1 >= 0 and sy_1 < H and sx_1 >= 0 and sx_1 < W) and not invalid_1       <L 94>
                var_100 = (var_75 >= var_99);
                var_101 = (var_75 < var_H);
                var_103 = (var_85 >= var_102);
                var_104 = (var_85 < var_W);
                var_105 = var_100 && var_101 && var_103 && var_104;
                var_106 = wp::unot(var_59);
                var_107 = var_105 && var_106;
                // valid_2 = (sy_2 >= 0 and sy_2 < H and sx_2 >= 0 and sx_2 < W) and not invalid_2       <L 95>
                var_109 = (var_77 >= var_108);
                var_110 = (var_77 < var_H);
                var_112 = (var_87 >= var_111);
                var_113 = (var_87 < var_W);
                var_114 = var_109 && var_110 && var_112 && var_113;
                var_115 = wp::unot(var_60);
                var_116 = var_114 && var_115;
                // valid_3 = (sy_3 >= 0 and sy_3 < H and sx_3 >= 0 and sx_3 < W) and not invalid_3       <L 96>
                var_118 = (var_79 >= var_117);
                var_119 = (var_79 < var_H);
                var_121 = (var_89 >= var_120);
                var_122 = (var_89 < var_W);
                var_123 = var_118 && var_119 && var_121 && var_122;
                var_124 = wp::unot(var_61);
                var_125 = var_123 && var_124;
                // idxc_0_y, idxc_0_x = wp.clamp(sy_0, 0, H-1), wp.clamp(sx_0, 0, W-1)            <L 98>
                var_128 = wp::sub(var_H, var_127);
                var_129 = wp::clamp(var_73, var_126, var_128);
                var_132 = wp::sub(var_W, var_131);
                var_133 = wp::clamp(var_83, var_130, var_132);
                // idxc_1_y, idxc_1_x = wp.clamp(sy_1, 0, H-1), wp.clamp(sx_1, 0, W-1)            <L 99>
                var_136 = wp::sub(var_H, var_135);
                var_137 = wp::clamp(var_75, var_134, var_136);
                var_140 = wp::sub(var_W, var_139);
                var_141 = wp::clamp(var_85, var_138, var_140);
                // idxc_2_y, idxc_2_x = wp.clamp(sy_2, 0, H-1), wp.clamp(sx_2, 0, W-1)            <L 100>
                var_144 = wp::sub(var_H, var_143);
                var_145 = wp::clamp(var_77, var_142, var_144);
                var_148 = wp::sub(var_W, var_147);
                var_149 = wp::clamp(var_87, var_146, var_148);
                // idxc_3_y, idxc_3_x = wp.clamp(sy_3, 0, H-1), wp.clamp(sx_3, 0, W-1)            <L 101>
                var_152 = wp::sub(var_H, var_151);
                var_153 = wp::clamp(var_79, var_150, var_152);
                var_156 = wp::sub(var_W, var_155);
                var_157 = wp::clamp(var_89, var_154, var_156);
                // pix_0 = wp.where(valid_0, img[idxc_0_y, idxc_0_x], wp.int32(0))                <L 103>
                var_158 = wp::address(var_img, var_129, var_133);
                var_160 = wp::int32(var_159);
                var_162 = wp::load(var_158);
                var_161 = wp::where(var_98, var_162, var_160);
                // pix_1 = wp.where(valid_1, img[idxc_1_y, idxc_1_x], wp.int32(0))                <L 104>
                var_163 = wp::address(var_img, var_137, var_141);
                var_165 = wp::int32(var_164);
                var_167 = wp::load(var_163);
                var_166 = wp::where(var_107, var_167, var_165);
                // pix_2 = wp.where(valid_2, img[idxc_2_y, idxc_2_x], wp.int32(0))                <L 105>
                var_168 = wp::address(var_img, var_145, var_149);
                var_170 = wp::int32(var_169);
                var_172 = wp::load(var_168);
                var_171 = wp::where(var_116, var_172, var_170);
                // pix_3 = wp.where(valid_3, img[idxc_3_y, idxc_3_x], wp.int32(0))                <L 106>
                var_173 = wp::address(var_img, var_153, var_157);
                var_175 = wp::int32(var_174);
                var_177 = wp::load(var_173);
                var_176 = wp::where(var_125, var_177, var_175);
                // f = filt[ry, rx]                                                               <L 108>
                var_178 = wp::address(var_filt, var_71, var_81);
                var_180 = wp::load(var_178);
                var_179 = wp::copy(var_180);
                // acc_0 += pix_0 * f                                                             <L 110>
                var_181 = wp::mul(var_161, var_179);
                var_182 = wp::mul(var_161, var_179);
                var_183 = wp::add(var_63, var_182);
                // acc_1 += pix_1 * f                                                             <L 111>
                var_184 = wp::mul(var_166, var_179);
                var_185 = wp::mul(var_166, var_179);
                var_186 = wp::add(var_65, var_185);
                // acc_2 += pix_2 * f                                                             <L 112>
                var_187 = wp::mul(var_171, var_179);
                var_188 = wp::mul(var_171, var_179);
                var_189 = wp::add(var_67, var_188);
                // acc_3 += pix_3 * f                                                             <L 113>
                var_190 = wp::mul(var_176, var_179);
                var_191 = wp::mul(var_176, var_179);
                var_192 = wp::add(var_69, var_191);
                wp::assign(var_63, var_183);
                wp::assign(var_65, var_186);
                wp::assign(var_67, var_189);
                wp::assign(var_69, var_192);
                wp::adj_assign(var_69, var_192, adj_69, adj_192);
                wp::adj_assign(var_67, var_189, adj_67, adj_189);
                wp::adj_assign(var_65, var_186, adj_65, adj_186);
                wp::adj_assign(var_63, var_183, adj_63, adj_183);
                wp::adj_add(var_69, var_191, adj_69, adj_191, adj_192);
                wp::adj_mul(var_176, var_179, adj_176, adj_179, adj_191);
                wp::adj_mul(var_176, var_179, adj_176, adj_179, adj_190);
                // adj: acc_3 += pix_3 * f                                                        <L 113>
                wp::adj_add(var_67, var_188, adj_67, adj_188, adj_189);
                wp::adj_mul(var_171, var_179, adj_171, adj_179, adj_188);
                wp::adj_mul(var_171, var_179, adj_171, adj_179, adj_187);
                // adj: acc_2 += pix_2 * f                                                        <L 112>
                wp::adj_add(var_65, var_185, adj_65, adj_185, adj_186);
                wp::adj_mul(var_166, var_179, adj_166, adj_179, adj_185);
                wp::adj_mul(var_166, var_179, adj_166, adj_179, adj_184);
                // adj: acc_1 += pix_1 * f                                                        <L 111>
                wp::adj_add(var_63, var_182, adj_63, adj_182, adj_183);
                wp::adj_mul(var_161, var_179, adj_161, adj_179, adj_182);
                wp::adj_mul(var_161, var_179, adj_161, adj_179, adj_181);
                // adj: acc_0 += pix_0 * f                                                        <L 110>
                wp::adj_copy(var_180, adj_178, adj_179);
                wp::adj_address(var_filt, var_71, var_81, adj_filt, adj_71, adj_81, adj_178);
                // adj: f = filt[ry, rx]                                                          <L 108>
                wp::adj_where(var_125, var_177, var_175, adj_125, adj_173, adj_175, adj_176);
                wp::adj_int32(var_174, adj_174, adj_175);
                wp::adj_address(var_img, var_153, var_157, adj_img, adj_153, adj_157, adj_173);
                // adj: pix_3 = wp.where(valid_3, img[idxc_3_y, idxc_3_x], wp.int32(0))           <L 106>
                wp::adj_where(var_116, var_172, var_170, adj_116, adj_168, adj_170, adj_171);
                wp::adj_int32(var_169, adj_169, adj_170);
                wp::adj_address(var_img, var_145, var_149, adj_img, adj_145, adj_149, adj_168);
                // adj: pix_2 = wp.where(valid_2, img[idxc_2_y, idxc_2_x], wp.int32(0))           <L 105>
                wp::adj_where(var_107, var_167, var_165, adj_107, adj_163, adj_165, adj_166);
                wp::adj_int32(var_164, adj_164, adj_165);
                wp::adj_address(var_img, var_137, var_141, adj_img, adj_137, adj_141, adj_163);
                // adj: pix_1 = wp.where(valid_1, img[idxc_1_y, idxc_1_x], wp.int32(0))           <L 104>
                wp::adj_where(var_98, var_162, var_160, adj_98, adj_158, adj_160, adj_161);
                wp::adj_int32(var_159, adj_159, adj_160);
                wp::adj_address(var_img, var_129, var_133, adj_img, adj_129, adj_133, adj_158);
                // adj: pix_0 = wp.where(valid_0, img[idxc_0_y, idxc_0_x], wp.int32(0))           <L 103>
                wp::adj_clamp(var_89, var_154, var_156, adj_89, adj_154, adj_156, adj_157);
                wp::adj_sub(var_W, var_155, adj_W, adj_155, adj_156);
                wp::adj_clamp(var_79, var_150, var_152, adj_79, adj_150, adj_152, adj_153);
                wp::adj_sub(var_H, var_151, adj_H, adj_151, adj_152);
                // adj: idxc_3_y, idxc_3_x = wp.clamp(sy_3, 0, H-1), wp.clamp(sx_3, 0, W-1)       <L 101>
                wp::adj_clamp(var_87, var_146, var_148, adj_87, adj_146, adj_148, adj_149);
                wp::adj_sub(var_W, var_147, adj_W, adj_147, adj_148);
                wp::adj_clamp(var_77, var_142, var_144, adj_77, adj_142, adj_144, adj_145);
                wp::adj_sub(var_H, var_143, adj_H, adj_143, adj_144);
                // adj: idxc_2_y, idxc_2_x = wp.clamp(sy_2, 0, H-1), wp.clamp(sx_2, 0, W-1)       <L 100>
                wp::adj_clamp(var_85, var_138, var_140, adj_85, adj_138, adj_140, adj_141);
                wp::adj_sub(var_W, var_139, adj_W, adj_139, adj_140);
                wp::adj_clamp(var_75, var_134, var_136, adj_75, adj_134, adj_136, adj_137);
                wp::adj_sub(var_H, var_135, adj_H, adj_135, adj_136);
                // adj: idxc_1_y, idxc_1_x = wp.clamp(sy_1, 0, H-1), wp.clamp(sx_1, 0, W-1)       <L 99>
                wp::adj_clamp(var_83, var_130, var_132, adj_83, adj_130, adj_132, adj_133);
                wp::adj_sub(var_W, var_131, adj_W, adj_131, adj_132);
                wp::adj_clamp(var_73, var_126, var_128, adj_73, adj_126, adj_128, adj_129);
                wp::adj_sub(var_H, var_127, adj_H, adj_127, adj_128);
                // adj: idxc_0_y, idxc_0_x = wp.clamp(sy_0, 0, H-1), wp.clamp(sx_0, 0, W-1)       <L 98>
                // adj: valid_3 = (sy_3 >= 0 and sy_3 < H and sx_3 >= 0 and sx_3 < W) and not invalid_3  <L 96>
                // adj: valid_2 = (sy_2 >= 0 and sy_2 < H and sx_2 >= 0 and sx_2 < W) and not invalid_2  <L 95>
                // adj: valid_1 = (sy_1 >= 0 and sy_1 < H and sx_1 >= 0 and sx_1 < W) and not invalid_1  <L 94>
                // adj: valid_0 = (sy_0 >= 0 and sy_0 < H and sx_0 >= 0 and sx_0 < W) and not invalid_0  <L 93>
                wp::adj_sub(var_88, var_14, adj_88, adj_14, adj_89);
                wp::adj_add(var_50, var_81, adj_50, adj_81, adj_88);
                // adj: sx_3 = x_3 + rx - HALO_X                                                  <L 91>
                wp::adj_sub(var_86, var_14, adj_86, adj_14, adj_87);
                wp::adj_add(var_49, var_81, adj_49, adj_81, adj_86);
                // adj: sx_2 = x_2 + rx - HALO_X                                                  <L 90>
                wp::adj_sub(var_84, var_14, adj_84, adj_14, adj_85);
                wp::adj_add(var_48, var_81, adj_48, adj_81, adj_84);
                // adj: sx_1 = x_1 + rx - HALO_X                                                  <L 89>
                wp::adj_sub(var_82, var_14, adj_82, adj_14, adj_83);
                wp::adj_add(var_47, var_81, adj_47, adj_81, adj_82);
                // adj: sx_0 = x_0 + rx - HALO_X                                                  <L 88>
            	goto start_for_2;
            end_for_2:;
            wp::adj_range(var_S, adj_S, adj_80);
            // adj: for rx in range(S):                                                           <L 87>
            wp::adj_sub(var_78, var_12, adj_78, adj_12, adj_79);
            wp::adj_add(var_46, var_71, adj_46, adj_71, adj_78);
            // adj: sy_3 = y_3 + ry - HALO_Y                                                      <L 85>
            wp::adj_sub(var_76, var_12, adj_76, adj_12, adj_77);
            wp::adj_add(var_45, var_71, adj_45, adj_71, adj_76);
            // adj: sy_2 = y_2 + ry - HALO_Y                                                      <L 84>
            wp::adj_sub(var_74, var_12, adj_74, adj_12, adj_75);
            wp::adj_add(var_44, var_71, adj_44, adj_71, adj_74);
            // adj: sy_1 = y_1 + ry - HALO_Y                                                      <L 83>
            wp::adj_sub(var_72, var_12, adj_72, adj_12, adj_73);
            wp::adj_add(var_43, var_71, adj_43, adj_71, adj_72);
            // adj: sy_0 = y_0 + ry - HALO_Y                                                      <L 82>
        	goto start_for_0;
        end_for_0:;
        wp::adj_range(var_R, adj_R, adj_70);
        // adj: for ry in range(R):                                                               <L 81>
        wp::adj_int32(var_68, adj_68, adj_69);
        // adj: acc_3 = wp.int32(0)                                                               <L 79>
        wp::adj_int32(var_66, adj_66, adj_67);
        // adj: acc_2 = wp.int32(0)                                                               <L 78>
        wp::adj_int32(var_64, adj_64, adj_65);
        // adj: acc_1 = wp.int32(0)                                                               <L 77>
        wp::adj_int32(var_62, adj_62, adj_63);
        // adj: acc_0 = wp.int32(0)                                                               <L 76>
        wp::adj_copy(var_58, adj_58, adj_61);
        // adj: invalid_3 = invalid_0                                                             <L 74>
        wp::adj_copy(var_58, adj_58, adj_60);
        // adj: invalid_2 = invalid_0                                                             <L 73>
        wp::adj_copy(var_58, adj_58, adj_59);
        // adj: invalid_1 = invalid_0                                                             <L 72>
        // adj: invalid_0 = (y_0 < 0 or y_0 >= H or x_0 < 0 or x_0 >= W) or outBound_0            <L 71>
        wp::adj_add(var_17, var_42, adj_17, adj_42, adj_50);
        // adj: x_3 = offset_x + tx_3                                                             <L 69>
        wp::adj_add(var_17, var_40, adj_17, adj_40, adj_49);
        // adj: x_2 = offset_x + tx_2                                                             <L 68>
        wp::adj_add(var_17, var_38, adj_17, adj_38, adj_48);
        // adj: x_1 = offset_x + tx_1                                                             <L 67>
        wp::adj_add(var_17, var_36, adj_17, adj_36, adj_47);
        // adj: x_0 = offset_x + tx_0                                                             <L 66>
        wp::adj_add(var_15, var_35, adj_15, adj_35, adj_46);
        // adj: y_3 = offset_y + ty_3                                                             <L 64>
        wp::adj_add(var_15, var_34, adj_15, adj_34, adj_45);
        // adj: y_2 = offset_y + ty_2                                                             <L 63>
        wp::adj_add(var_15, var_33, adj_15, adj_33, adj_44);
        // adj: y_1 = offset_y + ty_1                                                             <L 62>
        wp::adj_add(var_15, var_32, adj_15, adj_32, adj_43);
        // adj: y_0 = offset_y + ty_0                                                             <L 61>
        wp::adj_add(var_36, var_41, adj_36, adj_41, adj_42);
        // adj: tx_3 = tx_0 + 3                                                                   <L 59>
        wp::adj_add(var_36, var_39, adj_36, adj_39, adj_40);
        // adj: tx_2 = tx_0 + 2                                                                   <L 58>
        wp::adj_add(var_36, var_37, adj_36, adj_37, adj_38);
        // adj: tx_1 = tx_0 + 1                                                                   <L 57>
        wp::adj_mod(var_30, var_16, adj_30, adj_16, adj_36);
        // adj: tx_0 = flat_idx_0 % TILE_X                                                        <L 56>
        wp::adj_copy(var_32, adj_32, adj_35);
        // adj: ty_3 = ty_0                                                                       <L 54>
        wp::adj_copy(var_32, adj_32, adj_34);
        // adj: ty_2 = ty_0                                                                       <L 53>
        wp::adj_copy(var_32, adj_32, adj_33);
        // adj: ty_1 = ty_0                                                                       <L 52>
        // adj: ty_0 = flat_idx_0 // TILE_X                                                       <L 51>
        // adj: outBound_0 = flat_idx_0 >= outputs_per_tile                                       <L 49>
        wp::adj_copy(var_29, adj_29, adj_30);
        // adj: flat_idx_0 = base_flat                                                            <L 47>
        wp::adj_add(var_27, var_28, adj_27, adj_28, adj_29);
        wp::adj_mul(var_19, var_26, adj_19, adj_26, adj_28);
        wp::adj_mul(var_21, var_24, adj_21, adj_24, adj_27);
        // adj: base_flat = warp_id * outputs_per_warp + lane * outputs_per_lane                  <L 45>
        // adj: outputs_per_lane = outputs_per_warp // 32                                         <L 43>
        // adj: outputs_per_warp = outputs_per_tile // 32                                         <L 42>
        wp::adj_mul(var_3, var_16, adj_3, adj_16, adj_22);
        // adj: outputs_per_tile = TILE_Y * TILE_X                                                <L 41>
        // adj: warp_id = tid >> 5                                                                <L 39>
        // adj: lane = tid & 31                                                                   <L 38>
        wp::adj_mul(var_10, var_16, adj_10, adj_16, adj_17);
        // adj: offset_x = pid_1 * TILE_X                                                         <L 36>
        wp::adj_mul(var_9, var_3, adj_9, adj_3, adj_15);
        // adj: offset_y = pid_0 * TILE_Y                                                         <L 35>
        // adj: HALO_X = S // 2                                                                   <L 33>
        // adj: HALO_Y = R // 2                                                                   <L 32>
        // adj: pid_1 = pid // num_block_0                                                        <L 30>
        wp::adj_mod(var_8, var_7, adj_8, adj_7, adj_9);
        // adj: pid_0 = pid % num_block_0                                                         <L 29>
        // adj: pid = gtid // TILE_THREADS                                                        <L 28>
        wp::adj_sub(var_4, var_5, adj_4, adj_5, adj_6);
        wp::adj_add(var_H, var_3, adj_H, adj_3, adj_4);
        // adj: num_block_0 = (H + TILE_Y - 1) // TILE_Y                                          <L 27>
        wp::adj_mod(var_0, var_1, adj_0, adj_1, adj_2);
        // adj: tid = gtid % TILE_THREADS                                                         <L 26>
        // adj: gtid = wp.tid()                                                                   <L 25>
        // adj: def conv2d_kernel(                                                                <L 16>
        continue;
    }
}

