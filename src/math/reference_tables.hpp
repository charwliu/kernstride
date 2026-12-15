/** @file
 * @brief 本机系统标量expf/logf的原始系数位与查表数据；独立实现仅使用数值定义。 */
#pragma once
#ifdef __METAL_VERSION__
/** @brief Metal中的64位整数表项。 */
using ReferenceTableWord = ulong;
/** @brief Metal只读常量地址空间。 */
#define ENGINE_REFERENCE_TABLE constant
#else
#include <cstdint>
/** @brief CPU诊断中的原始64位表项。 */
using ReferenceTableWord = uint64_t;
/** @brief CPU诊断共享的内联常量。 */
#define ENGINE_REFERENCE_TABLE inline constexpr
#endif
/** @brief exp_constants的固定原始F64位。 */
ENGINE_REFERENCE_TABLE ReferenceTableWord reference_scalar_exp_constants[4] = {
    0x40671547652b82feull,
    0x4338000000000000ull,
    0x3eeebfbdff30d656ull,
    0x3f762e4453e10daeull,
};
/** @brief exp_table的固定原始F64位。 */
ENGINE_REFERENCE_TABLE ReferenceTableWord reference_scalar_exp_table[128] = {
    0x3ff0000000000000ull, 0x3feff63da9fb3335ull, 0x3fefec9a3e778061ull, 0x3fefe315e86e7f85ull, 0x3fefd9b0d3158574ull,
    0x3fefd06b29ddf6deull, 0x3fefc74518759bc8ull, 0x3fefbe3ecac6f383ull, 0x3fefb5586cf9890full, 0x3fefac922b7247f7ull,
    0x3fefa3ec32d3d1a2ull, 0x3fef9b66affed31bull, 0x3fef9301d0125b51ull, 0x3fef8abdc06c31ccull, 0x3fef829aaea92de0ull,
    0x3fef7a98c8a58e51ull, 0x3fef72b83c7d517bull, 0x3fef6af9388c8deaull, 0x3fef635beb6fcb75ull, 0x3fef5be084045cd4ull,
    0x3fef54873168b9aaull, 0x3fef4d5022fcd91dull, 0x3fef463b88628cd6ull, 0x3fef3f49917ddc96ull, 0x3fef387a6e756238ull,
    0x3fef31ce4fb2a63full, 0x3fef2b4565e27cddull, 0x3fef24dfe1f56381ull, 0x3fef1e9df51fdee1ull, 0x3fef187fd0dad990ull,
    0x3fef1285a6e4030bull, 0x3fef0cafa93e2f56ull, 0x3fef06fe0a31b715ull, 0x3fef0170fc4cd831ull, 0x3feefc08b26416ffull,
    0x3feef6c55f929ff1ull, 0x3feef1a7373aa9cbull, 0x3feeecae6d05d866ull, 0x3feee7db34e59ff7ull, 0x3feee32dc313a8e5ull,
    0x3feedea64c123422ull, 0x3feeda4504ac801cull, 0x3feed60a21f72e2aull, 0x3feed1f5d950a897ull, 0x3feece086061892dull,
    0x3feeca41ed1d0057ull, 0x3feec6a2b5c13cd0ull, 0x3feec32af0d7d3deull, 0x3feebfdad5362a27ull, 0x3feebcb299fddd0dull,
    0x3feeb9b2769d2ca7ull, 0x3feeb6daa2cf6642ull, 0x3feeb42b569d4f82ull, 0x3feeb1a4ca5d920full, 0x3feeaf4736b527daull,
    0x3feead12d497c7fdull, 0x3feeab07dd485429ull, 0x3feea9268a5946b7ull, 0x3feea76f15ad2148ull, 0x3feea5e1b976dc09ull,
    0x3feea47eb03a5585ull, 0x3feea34634ccc320ull, 0x3feea23882552225ull, 0x3feea155d44ca973ull, 0x3feea09e667f3bcdull,
    0x3feea012750bdabfull, 0x3fee9fb23c651a2full, 0x3fee9f7df9519484ull, 0x3fee9f75e8ec5f74ull, 0x3fee9f9a48a58174ull,
    0x3fee9feb564267c9ull, 0x3feea0694fde5d3full, 0x3feea11473eb0187ull, 0x3feea1ed0130c132ull, 0x3feea2f336cf4e62ull,
    0x3feea427543e1a12ull, 0x3feea589994cce13ull, 0x3feea71a4623c7adull, 0x3feea8d99b4492edull, 0x3feeaac7d98a6699ull,
    0x3feeace5422aa0dbull, 0x3feeaf3216b5448cull, 0x3feeb1ae99157736ull, 0x3feeb45b0b91ffc6ull, 0x3feeb737b0cdc5e5ull,
    0x3feeba44cbc8520full, 0x3feebd829fde4e50ull, 0x3feec0f170ca07baull, 0x3feec49182a3f090ull, 0x3feec86319e32323ull,
    0x3feecc667b5de565ull, 0x3feed09bec4a2d33ull, 0x3feed503b23e255dull, 0x3feed99e1330b358ull, 0x3feede6b5579fdbfull,
    0x3feee36bbfd3f37aull, 0x3feee89f995ad3adull, 0x3feeee07298db666ull, 0x3feef3a2b84f15fbull, 0x3feef9728de5593aull,
    0x3feeff76f2fb5e47ull, 0x3fef05b030a1064aull, 0x3fef0c1e904bc1d2ull, 0x3fef12c25bd71e09ull, 0x3fef199bdd85529cull,
    0x3fef20ab5fffd07aull, 0x3fef27f12e57d14bull, 0x3fef2f6d9406e7b5ull, 0x3fef3720dcef9069ull, 0x3fef3f0b555dc3faull,
    0x3fef472d4a07897cull, 0x3fef4f87080d89f2ull, 0x3fef5818dcfba487ull, 0x3fef60e316c98398ull, 0x3fef69e603db3285ull,
    0x3fef7321f301b460ull, 0x3fef7c97337b9b5full, 0x3fef864614f5a129ull, 0x3fef902ee78b3ff6ull, 0x3fef9a51fbc74c83ull,
    0x3fefa4afa2a490daull, 0x3fefaf482d8e67f1ull, 0x3fefba1bee615a27ull, 0x3fefc52b376bba97ull, 0x3fefd0765b6e4540ull,
    0x3fefdbfdad9cbe14ull, 0x3fefe7c1819e90d8ull, 0x3feff3c22b8f71f1ull,
};
/** @brief log_coeffs的固定原始F64位。 */
ENGINE_REFERENCE_TABLE ReferenceTableWord reference_scalar_log_coeffs[4] = {
    0x3fd55561555ccbadull,
    0xbfe00006000349d2ull,
    0x3fefffffffff6666ull,
    0x3fe62e42fefa39efull,
};
/** @brief log_table的固定原始F64位。 */
ENGINE_REFERENCE_TABLE ReferenceTableWord reference_scalar_log_table[258] = {
    0x3ff0000000000000ull, 0x0000000000000000ull, 0x3fefc07f01fc07f0ull, 0x3f7fe02a6b106789ull, 0x3fef81f81f81f820ull,
    0x3f8fc0a8b0fc03e4ull, 0x3fef44659e4a4271ull, 0x3f97b91b07d5b11bull, 0x3fef07c1f07c1f08ull, 0x3f9f829b0e783300ull,
    0x3feecc07b301ecc0ull, 0x3fa39e87b9febd60ull, 0x3fee9131abf0b767ull, 0x3fa77458f632dcfcull, 0x3fee573ac901e574ull,
    0x3fab42dd711971bfull, 0x3fee1e1e1e1e1e1eull, 0x3faf0a30c01162a6ull, 0x3fede5d6e3f8868aull, 0x3fb16536eea37ae1ull,
    0x3fedae6076b981dbull, 0x3fb341d7961bd1d1ull, 0x3fed77b654b82c34ull, 0x3fb51b073f06183full, 0x3fed41d41d41d41dull,
    0x3fb6f0d28ae56b4cull, 0x3fed0cb58f6ec074ull, 0x3fb8c345d6319b21ull, 0x3fecd85689039b0bull, 0x3fba926d3a4ad563ull,
    0x3feca4b3055ee191ull, 0x3fbc5e548f5bc743ull, 0x3fec71c71c71c71cull, 0x3fbe27076e2af2e6ull, 0x3fec3f8f01c3f8f0ull,
    0x3fbfec9131dbeabbull, 0x3fec0e070381c0e0ull, 0x3fc0d77e7cd08e59ull, 0x3febdd2b899406f7ull, 0x3fc1b72ad52f67a0ull,
    0x3febacf914c1bad0ull, 0x3fc29552f81ff523ull, 0x3feb7d6c3dda338bull, 0x3fc371fc201e8f74ull, 0x3feb4e81b4e81b4full,
    0x3fc44d2b6ccb7d1eull, 0x3feb2036406c80d9ull, 0x3fc526e5e3a1b438ull, 0x3feaf286bca1af28ull, 0x3fc5ff3070a793d4ull,
    0x3feac5701ac5701bull, 0x3fc6d60fe719d21dull, 0x3fea98ef606a63beull, 0x3fc7ab890210d909ull, 0x3fea6d01a6d01a6dull,
    0x3fc87fa06520c911ull, 0x3fea41a41a41a41aull, 0x3fc9525a9cf456b4ull, 0x3fea16d3f97a4b02ull, 0x3fca23bc1fe2b563ull,
    0x3fe9ec8e951033d9ull, 0x3fcaf3c94e80bff3ull, 0x3fe9c2d14ee4a102ull, 0x3fcbc286742d8cd6ull, 0x3fe999999999999aull,
    0x3fcc8ff7c79a9a22ull, 0x3fe970e4f80cb872ull, 0x3fcd5c216b4fbb91ull, 0x3fe948b0fcd6e9e0ull, 0x3fce27076e2af2e6ull,
    0x3fe920fb49d0e229ull, 0x3fcef0adcbdc5936ull, 0x3fe8f9c18f9c18faull, 0x3fcfb9186d5e3e2bull, 0x3fe8d3018d3018d3ull,
    0x3fd0402594b4d041ull, 0x3fe8acb90f6bf3aaull, 0x3fd0a324e27390e3ull, 0x3fe886e5f0abb04aull, 0x3fd1058bf9ae4ad5ull,
    0x3fe8618618618618ull, 0x3fd1675cababa60eull, 0x3fe83c977ab2beddull, 0x3fd1c898c16999fbull, 0x3fe8181818181818ull,
    0x3fd22941fbcf7966ull, 0x3fe7f405fd017f40ull, 0x3fd2895a13de86a3ull, 0x3fe7d05f417d05f4ull, 0x3fd2e8e2bae11d31ull,
    0x3fe7ad2208e0ecc3ull, 0x3fd347dd9a987d55ull, 0x3fe78a4c8178a4c8ull, 0x3fd3a64c556945eaull, 0x3fe767dce434a9b1ull,
    0x3fd404308686a7e4ull, 0x3fe745d1745d1746ull, 0x3fd4618bc21c5ec2ull, 0x3fe724287f46debcull, 0x3fd4be5f957778a1ull,
    0x3fe702e05c0b8170ull, 0x3fd51aad872df82dull, 0x3fe6e1f76b4337c7ull, 0x3fd5767717455a6cull, 0x3fe6c16c16c16c17ull,
    0x3fd5d1bdbf5809caull, 0x3fe6a13cd1537290ull, 0x3fd62c82f2b9c795ull, 0x3fe6816816816817ull, 0x3fd686c81e9b14afull,
    0x3fe661ec6a5122f9ull, 0x3fd6e08eaa2ba1e4ull, 0x3fe642c8590b2164ull, 0x3fd739d7f6bbd007ull, 0x3fe623fa77016240ull,
    0x3fd792a55fdd47a2ull, 0x3fe6058160581606ull, 0x3fd7eaf83b82afc3ull, 0x3fe5e75bb8d015e7ull, 0x3fd842d1da1e8b17ull,
    0x3fe5c9882b931057ull, 0x3fd89a3386c1425bull, 0x3fe5ac056b015ac0ull, 0x3fd8f11e873662c7ull, 0x3fe58ed2308158edull,
    0x3fd947941c2116fbull, 0x3fe571ed3c506b3aull, 0x3fd99d958117e08bull, 0x3fe5555555555555ull, 0xbfd269621134db92ull,
    0x3fe5390948f40febull, 0xbfd214456d0eb8d4ull, 0x3fe51d07eae2f815ull, 0xbfd1bf99635a6b95ull, 0x3fe5015015015015ull,
    0xbfd16b5ccbacfb73ull, 0x3fe4e5e0a72f0539ull, 0xbfd1178e8227e47cull, 0x3fe4cab88725af6eull, 0xbfd0c42d676162e3ull,
    0x3fe4afd6a052bf5bull, 0xbfd07138604d5862ull, 0x3fe49539e3b2d067ull, 0xbfd01eae5626c691ull, 0x3fe47ae147ae147bull,
    0xbfcf991c6cb3b379ull, 0x3fe460cbc7f5cf9aull, 0xbfcef5ade4dcffe6ull, 0x3fe446f86562d9fbull, 0xbfce530effe71012ull,
    0x3fe42d6625d51f87ull, 0xbfcdb13db0d48940ull, 0x3fe4141414141414ull, 0xbfcd1037f2655e7bull, 0x3fe3fb013fb013fbull,
    0xbfcc6ffbc6f00f71ull, 0x3fe3e22cbce4a902ull, 0xbfcbd087383bd8adull, 0x3fe3c995a47babe7ull, 0xbfcb31d8575bce3dull,
    0x3fe3b13b13b13b14ull, 0xbfca93ed3c8ad9e3ull, 0x3fe3991c2c187f63ull, 0xbfc9f6c407089664ull, 0x3fe3813813813814ull,
    0xbfc95a5adcf7017full, 0x3fe3698df3de0748ull, 0xbfc8beafeb38fe8cull, 0x3fe3521cfb2b78c1ull, 0xbfc823c16551a3c2ull,
    0x3fe33ae45b57bcb2ull, 0xbfc7898d85444c73ull, 0x3fe323e34a2b10bfull, 0xbfc6f0128b756abcull, 0x3fe30d190130d190ull,
    0xbfc6574ebe8c133aull, 0x3fe2f684bda12f68ull, 0xbfc5bf406b543db2ull, 0x3fe2e025c04b8097ull, 0xbfc527e5e4a1b58dull,
    0x3fe2c9fb4d812ca0ull, 0xbfc4913d8333b561ull, 0x3fe2b404ad012b40ull, 0xbfc3fb45a59928ccull, 0x3fe29e4129e4129eull,
    0xbfc365fcb0159016ull, 0x3fe288b01288b013ull, 0xbfc2d1610c86813aull, 0x3fe27350b8812735ull, 0xbfc23d712a49c202ull,
    0x3fe25e22708092f1ull, 0xbfc1aa2b7e23f72aull, 0x3fe2492492492492ull, 0xbfc1178e8227e47cull, 0x3fe23456789abcdfull,
    0xbfc08598b59e3a07ull, 0x3fe21fb78121fb78ull, 0xbfbfe89139dbd566ull, 0x3fe20b470c67c0d9ull, 0xbfbec739830a1120ull,
    0x3fe1f7047dc11f70ull, 0xbfbda727638446a2ull, 0x3fe1e2ef3b3fb874ull, 0xbfbc885801bc4b23ull, 0x3fe1cf06ada2811dull,
    0xbfbb6ac88dad5b1cull, 0x3fe1bb4a4046ed29ull, 0xbfba4e7640b1bc38ull, 0x3fe1a7b9611a7b96ull, 0xbfb9335e5d594989ull,
    0x3fe19453808ca29cull, 0xbfb8197e2f40e3f0ull, 0x3fe1811811811812ull, 0xbfb700d30aeac0e1ull, 0x3fe16e0689427379ull,
    0xbfb5e95a4d9791cbull, 0x3fe15b1e5f75270dull, 0xbfb4d3115d207eacull, 0x3fe1485f0e0acd3bull, 0xbfb3bdf5a7d1ee64ull,
    0x3fe135c81135c811ull, 0xbfb2aa04a44717a5ull, 0x3fe12358e75d3033ull, 0xbfb1973bd1465567ull, 0x3fe1111111111111ull,
    0xbfb08598b59e3a07ull, 0x3fe0fef010fef011ull, 0xbfaeea31c006b87cull, 0x3fe0ecf56be69c90ull, 0xbfaccb73cdddb2ccull,
    0x3fe0db20a88f4696ull, 0xbfaaaef2d0fb10fcull, 0x3fe0c9714fbcda3bull, 0xbfa894aa149fb343ull, 0x3fe0b7e6ec259dc8ull,
    0xbfa67c94f2d4bb58ull, 0x3fe0a6810a6810a7ull, 0xbfa466aed42de3eaull, 0x3fe0953f39010954ull, 0xbfa252f32f8d183full,
    0x3fe0842108421084ull, 0xbfa0415d89e74444ull, 0x3fe073260a47f7c6ull, 0xbf9c63d2ec14aaf2ull, 0x3fe0624dd2f1a9fcull,
    0xbf98492528c8cabfull, 0x3fe05197f7d73404ull, 0xbf9432a925980cc1ull, 0x3fe0410410410410ull, 0xbf90205658935847ull,
    0x3fe03091b51f5e1aull, 0xbf882448a388a2aaull, 0x3fe0204081020408ull, 0xbf8010157588de71ull, 0x3fe0101010101010ull,
    0xbf70080559588b35ull, 0x3fe0000000000000ull, 0x0000000000000000ull,
};
#undef ENGINE_REFERENCE_TABLE
