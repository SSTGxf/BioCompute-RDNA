// Phoenix dispatcher unit test: identity classification, overrides and nominal figures.
#include "phoenix_arch.hpp"
#include <cstdio>
#include <cstdlib>
#include <cmath>
static int failures=0;
#define CHECK(x) do{if(!(x)){std::printf("FAIL %s:%d %s\n",__FILE__,__LINE__,#x);++failures;}}while(0)
int main(){
    using phoenix::Arch;
    CHECK(phoenix::classifyId(0x1002,0x731F)==Arch::N10);
    CHECK(phoenix::classifyId(0x1002,0x73A5)==Arch::N21);
    CHECK(phoenix::classifyId(0x1002,0x73BF)==Arch::N21);
    CHECK(phoenix::classifyId(0x1002,0x73DF)==Arch::N22);
    CHECK(phoenix::classifyId(0x1002,0x73FF)==Arch::RDNA2Other);
    CHECK(phoenix::classifyId(0x1002,0x744C)==Arch::RDNA3);
    CHECK(phoenix::classifyId(0x1002,0x7550)==Arch::RDNA4);
    CHECK(phoenix::classifyId(0x10DE,0x731F)==Arch::Generic);
    CHECK(phoenix::classifyId(0x1002,0x1234)==Arch::Generic);
    std::string note;
    auto n10=phoenix::detect(0x1002,0x731F,"AMD Radeon RX 5700 XT","auto",note);
    CHECK(n10.arch==Arch::N10&&n10.cus==40&&std::abs(n10.fp32Tflops-9.75)<1e-9&&n10.packedPreferSmallTiles&&note.empty());
    auto n21=phoenix::detect(0x1002,0x73A5,"AMD Radeon RX 6950 XT","auto",note);
    CHECK(n21.arch==Arch::N21&&n21.cus==80&&n21.infinityCacheMiB==128&&n21.tileGoal==80);
    auto n22=phoenix::detect(0x1002,0x73DF,"AMD Radeon RX 6700 XT","auto",note);
    CHECK(n22.arch==Arch::N22&&n22.cus==40&&std::abs(n22.fp16Tflops-26.43)<1e-9&&n22.infinityCacheMiB==96);
    // Name fallback when the device ID is unknown (e.g. a translated or virtual adapter).
    auto byName=phoenix::detect(0x1002,0xFFFF,"AMD Radeon RX 6700 XT","auto",note);
    CHECK(byName.arch==Arch::N22&&std::string(byName.detection)=="device_name");
    // Unknown boards in a known family get policies but no invented figures.
    auto n10other=phoenix::detect(0x1002,0x7310,"AMD Radeon Pro W5700X","auto",note);
    CHECK(n10other.arch==Arch::N10&&n10other.fp32Tflops==0&&phoenix::peakTflops(n10other,false)==0);
    auto forced=phoenix::detect(0x10DE,0x2204,"NVIDIA GeForce RTX 3090","n21",note);
    CHECK(forced.arch==Arch::N21&&std::string(forced.detection)=="user_override"&&note.find("override_differs")==0);
    phoenix::detect(0x1002,0x731F,"AMD Radeon RX 5700 XT","n99",note);
    CHECK(note=="unknown_override");
    auto generic=phoenix::detect(0x10005,0,"llvmpipe","auto",note);
    CHECK(generic.arch==Arch::Generic&&std::string(generic.detection)=="non_amd_device");
    // MFU convention: V4.1 report, 54,419,200 parameters at 12,829 tok/s on 9.75 TFLOPS = 42.96%.
    double mfu=100.0*12829.0*phoenix::flops6N(54419200.0)/(9.75e12);
    CHECK(std::abs(mfu-42.96)<0.01);
    if(failures)return 1;
    std::printf("phoenix_arch PASS\n");return 0;
}
