#include <vulkan/vulkan.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include "phoenix_arch.hpp"
using U=uint32_t;
using Vec=std::vector<float>;
static void ck(VkResult r,const char* s){
    if(r==VK_SUCCESS)return;
    std::string msg=std::string(s)+": "+std::to_string(r);
    // Apex Guard: actionable diagnostics for the two failures that need operator action.
    if(r==VK_ERROR_DEVICE_LOST)msg+=" (VK_ERROR_DEVICE_LOST: the GPU hung or the driver reset it, e.g. a Windows TDR. Check temperatures and factory clocks; isolate with graph_replay=0, whole_step=0 or apex_v31=0)";
    else if(r==VK_ERROR_OUT_OF_DEVICE_MEMORY||r==VK_ERROR_OUT_OF_HOST_MEMORY)msg+=" (out of memory: lower batch, set budget_mib, enable recompute=1 or close other GPU applications)";
    throw std::runtime_error(msg);
}
static void req(bool b,const char* s){if(!b)throw std::runtime_error(s);}
struct Buf{VkBuffer b{};VkDeviceMemory m{};VkDeviceSize size{};void* map{};U memoryType{};bool pooled{};};
struct ArenaBlock{VkDeviceMemory memory{};VkDeviceSize size{},used{};U type{};};
struct AsyncSlot{VkCommandBuffer command{};VkFence fence{};size_t staging{};bool pending{};};
struct P{U m,n,k,flags;};
static_assert(sizeof(P)==16);
class Engine{
    VkInstance instance{};VkDevice dev{};VkQueue queue{};VkPhysicalDeviceProperties prop{};
    VkPhysicalDeviceMemoryProperties mem{};VkCommandPool pool{};VkCommandBuffer cmd{};
    VkFence fence{};VkQueryPool query{},kernelQuery{};VkDescriptorSetLayout dsl{};VkPipelineLayout pl{};
    VkDescriptorPool dp{};std::array<VkPipeline,256> pipes{};std::vector<Buf> bufs;
    VkPipelineCache pipelineCache{};std::map<std::array<size_t,4>,VkDescriptorSet> descriptors;bool reuseDescriptors=false,persistentDescriptors=false;uint64_t descriptorHits=0,descriptorAllocations=0;U descriptorCapacity=256;bool graphDescriptors=false;std::map<uint64_t,VkCommandBuffer> graphs;uint64_t graphRecords=0,graphReplays=0;bool matrixEnabled=false;U matrixFormat=0,matrixDepth=16;bool useArena=false;std::vector<ArenaBlock> arenas;std::array<AsyncSlot,2> asyncSlots{};U asyncIndex{};
    uint64_t syncSubmissions=0,gpuSamples=0,smallUploads=0; double syncWallMs=0,gpuWallMs=0;bool profileGpu=false,profileKernels=false;std::vector<U> kernelTrace;std::map<U,std::pair<uint64_t,double>> kernelTotals;
    phoenix::Profile phoenixProfile{},phoenixDetected{};phoenix::Caps phoenixCaps{};std::string phoenixRequest="auto",phoenixNote,driverName,driverInfo;U driverId=0;std::string pciLocation;
    VkPhysicalDevice physical{};bool memoryBudget=false;size_t controlBuffer=SIZE_MAX;U layoutBindings=4;bool subgroupControl=false,enableVariantSubgroups=false;U subgroupMin=0,subgroupMax=0;U bits{};bool nativeHalf{};size_t stage{};VkDeviceSize allocated{},allocationLimit=std::numeric_limits<VkDeviceSize>::max();std::filesystem::path cachePath;
public:
    Engine()=default;Engine(const Engine&)=delete;Engine& operator=(const Engine&)=delete;
    ~Engine(){if(dev){vkDeviceWaitIdle(dev);
        if(pool)vkDestroyCommandPool(dev,pool,nullptr);
        if(dp)vkDestroyDescriptorPool(dev,dp,nullptr);
        for(auto p:pipes)if(p)vkDestroyPipeline(dev,p,nullptr);
        if(pipelineCache)vkDestroyPipelineCache(dev,pipelineCache,nullptr);
        if(pl)vkDestroyPipelineLayout(dev,pl,nullptr);
        if(dsl)vkDestroyDescriptorSetLayout(dev,dsl,nullptr);
        if(query)vkDestroyQueryPool(dev,query,nullptr);if(kernelQuery)vkDestroyQueryPool(dev,kernelQuery,nullptr);
        if(fence)vkDestroyFence(dev,fence,nullptr);
        for(auto& slot:asyncSlots)if(slot.fence)vkDestroyFence(dev,slot.fence,nullptr);
        for(auto& t:transfers)if(t.fence)vkDestroyFence(dev,t.fence,nullptr);
        for(auto& t:bufs){if(t.map)vkUnmapMemory(dev,t.m);if(t.b)vkDestroyBuffer(dev,t.b,nullptr);if(t.m&&!t.pooled)vkFreeMemory(dev,t.m,nullptr);}
        for(auto& block:arenas)if(block.memory)vkFreeMemory(dev,block.memory,nullptr);
        vkDestroyDevice(dev,nullptr);}if(instance)vkDestroyInstance(instance,nullptr);}
    void init(U idx,const std::filesystem::path& dir,VkDeviceSize staging,bool tuned=false,U requestedSubgroup=0,bool enableMatrix=false,U requestedFormat=0,U requestedDepth=16,bool retainDescriptors=false,bool graphMode=false,bool cachedStage=false){
        VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};ai.pApplicationName="BioCompute 0.9.7";
        U loader=VK_API_VERSION_1_0;
        auto enumerateVersion=reinterpret_cast<PFN_vkEnumerateInstanceVersion>(vkGetInstanceProcAddr(VK_NULL_HANDLE,"vkEnumerateInstanceVersion"));
        if(enumerateVersion)ck(enumerateVersion(&loader),"instance version");
        req(loader>=VK_API_VERSION_1_1,"Vulkan 1.1 loader required");
        ai.apiVersion=std::min(loader,U(VK_API_VERSION_1_3));
        VkInstanceCreateInfo ic{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};ic.pApplicationInfo=&ai;
        ck(vkCreateInstance(&ic,nullptr,&instance),"instance");
        U n=0;ck(vkEnumeratePhysicalDevices(instance,&n,nullptr),"device count");req(n>0,"No device");
        std::vector<VkPhysicalDevice> ds(n);ck(vkEnumeratePhysicalDevices(instance,&n,ds.data()),"devices");
        for(U i=0;i<n;++i){VkPhysicalDeviceProperties p{};vkGetPhysicalDeviceProperties(ds[i],&p);std::cout<<i<<": "<<p.deviceName<<"\n";}
        req(idx<n,"Invalid device index");auto phys=ds[idx];physical=phys;vkGetPhysicalDeviceProperties(phys,&prop);vkGetPhysicalDeviceMemoryProperties(phys,&mem);
        auto l=prop.limits;
        U api=std::min(ai.apiVersion,prop.apiVersion);
        req(prop.apiVersion>=VK_API_VERSION_1_1 && l.maxComputeWorkGroupInvocations>=128 &&
            l.maxComputeWorkGroupSize[0]>=128 && l.maxComputeWorkGroupSize[1]>=8 &&
            l.maxComputeSharedMemorySize>=2176 && l.maxPerStageDescriptorStorageBuffers>=4 &&
            l.maxDescriptorSetStorageBuffers>=4 && l.maxPushConstantsSize>=32,"Device limits insufficient");
        VkDeviceSize heap=0;for(U i=0;i<mem.memoryHeapCount;++i)if(mem.memoryHeaps[i].flags&VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)heap+=mem.memoryHeaps[i].size;
        std::cout<<"device="<<prop.deviceName<<" vendor="<<prop.vendorID<<" driver="<<prop.driverVersion<<" local_heap_bytes="<<heap<<"\n";
        U qn=0;vkGetPhysicalDeviceQueueFamilyProperties(phys,&qn,nullptr);std::vector<VkQueueFamilyProperties> qs(qn);vkGetPhysicalDeviceQueueFamilyProperties(phys,&qn,qs.data());
        U q=qn;for(U i=0;i<qn;++i)if(qs[i].queueCount&&(qs[i].queueFlags&VK_QUEUE_COMPUTE_BIT)){if(q==qn||(!qs[q].timestampValidBits&&qs[i].timestampValidBits))q=i;}
        req(q<qn,"No compute queue");bits=qs[q].timestampValidBits;
        float priority=1;VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};qi.queueFamilyIndex=q;qi.queueCount=1;qi.pQueuePriorities=&priority;
        VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};di.queueCreateInfoCount=1;di.pQueueCreateInfos=&qi;
        U ec=0;ck(vkEnumerateDeviceExtensionProperties(phys,nullptr,&ec,nullptr),"extension count");
        std::vector<VkExtensionProperties> ex(ec);ck(vkEnumerateDeviceExtensionProperties(phys,nullptr,&ec,ex.data()),"extensions");
        const char* halfExt=VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME;
        bool hasHalf=std::any_of(ex.begin(),ex.end(),[&](const auto& x){return std::strcmp(x.extensionName,halfExt)==0;});
        VkPhysicalDeviceShaderFloat16Int8Features half{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
        if(hasHalf||api>=VK_API_VERSION_1_2){VkPhysicalDeviceFeatures2 f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};f.pNext=&half;vkGetPhysicalDeviceFeatures2(phys,&f);nativeHalf=half.shaderFloat16==VK_TRUE;}
        std::vector<const char*> enabled;
        if(nativeHalf){half.shaderInt8=VK_FALSE;di.pNext=&half;if(api<VK_API_VERSION_1_2)enabled.push_back(halfExt);}
        const char* subgroupExt=VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME;
        VkPhysicalDeviceSubgroupSizeControlFeaturesEXT sgFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT};
        VkPhysicalDeviceSubgroupSizeControlPropertiesEXT sgProp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT};
        bool hasSG=std::any_of(ex.begin(),ex.end(),[&](const auto& x){return std::strcmp(x.extensionName,subgroupExt)==0;});
        if(hasSG||api>=VK_API_VERSION_1_3){
            VkPhysicalDeviceFeatures2 f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};f.pNext=&sgFeat;vkGetPhysicalDeviceFeatures2(phys,&f);
            VkPhysicalDeviceProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};p.pNext=&sgProp;vkGetPhysicalDeviceProperties2(phys,&p);
        }
        subgroupControl=(hasSG||api>=VK_API_VERSION_1_3)&&sgFeat.subgroupSizeControl&&(sgProp.requiredSubgroupSizeStages&VK_SHADER_STAGE_COMPUTE_BIT);subgroupMin=sgProp.minSubgroupSize;subgroupMax=sgProp.maxSubgroupSize;
        if(!requestedSubgroup&&enableVariantSubgroups&&subgroupControl){sgFeat.computeFullSubgroups=VK_FALSE;sgFeat.pNext=const_cast<void*>(di.pNext);di.pNext=&sgFeat;if(api<VK_API_VERSION_1_3)enabled.push_back(subgroupExt);}
        else subgroupControl=subgroupControl&&requestedSubgroup;
        if(requestedSubgroup){
            req((hasSG||api>=VK_API_VERSION_1_3)&&sgFeat.subgroupSizeControl&&(sgProp.requiredSubgroupSizeStages&VK_SHADER_STAGE_COMPUTE_BIT)
                &&requestedSubgroup>=sgProp.minSubgroupSize&&requestedSubgroup<=sgProp.maxSubgroupSize
                &&64/requestedSubgroup<=sgProp.maxComputeWorkgroupSubgroups,"Requested subgroup unsupported");
            if(enableMatrix)req(sgFeat.computeFullSubgroups,"Matrix path unavailable: full subgroup feature");
            sgFeat.computeFullSubgroups=enableMatrix?VK_TRUE:VK_FALSE;sgFeat.pNext=const_cast<void*>(di.pNext);di.pNext=&sgFeat;if(api<VK_API_VERSION_1_3)enabled.push_back(subgroupExt);
        }
        memoryBudget=std::any_of(ex.begin(),ex.end(),[](const auto& x){return std::strcmp(x.extensionName,VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)==0;});
        if(memoryBudget)enabled.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
        di.enabledExtensionCount=U(enabled.size());di.ppEnabledExtensionNames=enabled.data();
        std::cout<<"subgroup_size_control="<<((hasSG||api>=VK_API_VERSION_1_3)&&sgFeat.subgroupSizeControl)
                 <<" subgroup_min="<<sgProp.minSubgroupSize<<" subgroup_max="<<sgProp.maxSubgroupSize
                 <<" requested_gemm_subgroup="<<requestedSubgroup<<"\n";
        VkPhysicalDeviceSubgroupProperties subgroup{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};VkPhysicalDeviceIDProperties ids{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        props2.pNext=&subgroup;subgroup.pNext=&ids;vkGetPhysicalDeviceProperties2(phys,&props2);
        auto hex=[](const uint8_t* p){std::ostringstream out;out<<std::hex<<std::setfill('0');for(U i=0;i<VK_UUID_SIZE;++i)out<<std::setw(2)<<U(p[i]);return out.str();};
        std::string name=prop.deviceName;
        const char* family=isNavi21XT()?"rdna2_rx6950xt":prop.vendorID==0x1002&&name.find("9070 XT")!=std::string::npos?"rdna4_rx9070xt":
            prop.vendorID==0x1002&&name.find("5700 XT")!=std::string::npos?"rdna1_rx5700xt":"generic";
        std::cout<<"gpu_profile="<<family<<" device_uuid="<<hex(ids.deviceUUID)<<" driver_uuid="<<hex(ids.driverUUID)
                 <<" negotiated_api="<<api<<" queue_family="<<q<<" max_storage_bytes="<<l.maxStorageBufferRange<<"\n";
        // Apex V4.2 Phoenix dispatcher: identity -> profile, capabilities -> gates.
        if(api>=VK_API_VERSION_1_2){VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};p2.pNext=&drv;vkGetPhysicalDeviceProperties2(phys,&p2);driverId=U(drv.driverID);driverName=drv.driverName;driverInfo=drv.driverInfo;}
        bool pciExt=std::any_of(ex.begin(),ex.end(),[](const auto& x){return std::strcmp(x.extensionName,VK_EXT_PCI_BUS_INFO_EXTENSION_NAME)==0;});
        if(pciExt){VkPhysicalDevicePCIBusInfoPropertiesEXT pci{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};p2.pNext=&pci;vkGetPhysicalDeviceProperties2(phys,&p2);std::ostringstream o;o<<std::hex<<std::setfill('0')<<std::setw(4)<<pci.pciDomain<<':'<<std::setw(2)<<pci.pciBus<<':'<<std::setw(2)<<pci.pciDevice<<'.'<<pci.pciFunction;pciLocation=o.str();}
        phoenixCaps.fp16=nativeHalf;phoenixCaps.memoryBudget=memoryBudget;phoenixCaps.subgroupControl=(hasSG||api>=VK_API_VERSION_1_3)&&sgFeat.subgroupSizeControl;phoenixCaps.subgroupMin=sgProp.minSubgroupSize;phoenixCaps.subgroupMax=sgProp.maxSubgroupSize;
        phoenixCaps.sharedBytes=l.maxComputeSharedMemorySize;phoenixCaps.maxInvocations=l.maxComputeWorkGroupInvocations;phoenixCaps.controlBinding=l.maxPerStageDescriptorStorageBuffers>=5&&l.maxDescriptorSetStorageBuffers>=5;phoenixCaps.pciBusInfo=pciExt;
        for(U i=0;i<mem.memoryHeapCount;++i)if(mem.memoryHeaps[i].flags&VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)phoenixCaps.localHeap+=mem.memoryHeaps[i].size;
        {std::string unused;phoenixDetected=phoenix::detect(prop.vendorID,prop.deviceID,name,"auto",unused);phoenixProfile=phoenix::detect(prop.vendorID,prop.deviceID,name,phoenixRequest,phoenixNote);}
        req(phoenixNote!="unknown_override","Unknown phoenix_arch override (auto, generic, n10, n21, n22, rdna2, rdna3, rdna4)");
        std::cout<<"phoenix_arch_requested="<<phoenixRequest<<" phoenix_arch_detected="<<phoenixDetected.key<<" phoenix_arch_active="<<phoenixProfile.key
                 <<" phoenix_detection="<<phoenixProfile.detection<<" phoenix_gfx="<<phoenixProfile.gfx<<" phoenix_family=\""<<phoenixProfile.family<<"\""
                 <<" phoenix_tile_goal="<<phoenixProfile.tileGoal<<" phoenix_nominal_fp32_tflops="<<phoenixProfile.fp32Tflops<<" phoenix_nominal_fp16_tflops="<<phoenixProfile.fp16Tflops
                 <<" driver_id="<<driverId<<" driver_name=\""<<driverName<<"\" driver_info=\""<<driverInfo<<"\" pci_location="<<(pciLocation.empty()?"unavailable":pciLocation)
                 <<(phoenixNote.empty()?"":" phoenix_note="+phoenixNote)<<"\n";
#ifdef VK_KHR_cooperative_matrix
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrixFeature{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        VkPhysicalDevice16BitStorageFeatures storage16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
        VkPhysicalDeviceVulkanMemoryModelFeatures memoryModel{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES};
        bool tuple16=false;
        req(requestedFormat<=2&&(requestedDepth==16||requestedDepth==32)&&(!enableMatrix||requestedFormat!=0||requestedDepth==16),"Invalid matrix format/depth");
        VkComponentTypeKHR component=VK_COMPONENT_TYPE_FLOAT16_KHR;
#ifdef VK_KHR_shader_bfloat16
        VkPhysicalDeviceShaderBfloat16FeaturesKHR bf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR};
        if(requestedFormat==1)component=VK_COMPONENT_TYPE_BFLOAT16_KHR;
#else
        req(!enableMatrix||requestedFormat!=1,"Matrix path unavailable: BF16 headers");
#endif
#ifdef VK_EXT_shader_float8
        VkPhysicalDeviceShaderFloat8FeaturesEXT fp8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT};
        if(requestedFormat==2)component=VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT;
#else
        req(!enableMatrix||requestedFormat!=2,"Matrix path unavailable: FP8 headers");
#endif
        bool coopExt=std::any_of(ex.begin(),ex.end(),[](const auto& x){return std::strcmp(x.extensionName,VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)==0;});
        if(coopExt){
            VkPhysicalDeviceCooperativeMatrixFeaturesKHR cf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
            VkPhysicalDeviceFeatures2 ff{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};ff.pNext=&cf;vkGetPhysicalDeviceFeatures2(phys,&ff);
            std::cout<<"cooperative_matrix_feature="<<bool(cf.cooperativeMatrix)<<" cooperative_matrix_enabled=0\n";
            auto get=reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(vkGetInstanceProcAddr(instance,"vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
            U count=0;if(cf.cooperativeMatrix&&get&&get(phys,&count,nullptr)==VK_SUCCESS&&count<=4096){
                std::vector<VkCooperativeMatrixPropertiesKHR> modes(count);
                for(auto& x:modes)x.sType=VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                if(get(phys,&count,modes.data())==VK_SUCCESS)for(U i=0;i<count;++i){
                    auto& x=modes[i];
                    if(x.MSize==16&&x.NSize==16&&x.KSize==requestedDepth&&x.scope==VK_SCOPE_SUBGROUP_KHR&&x.AType==component&&x.BType==component&&x.CType==VK_COMPONENT_TYPE_FLOAT32_KHR&&x.ResultType==VK_COMPONENT_TYPE_FLOAT32_KHR&&!x.saturatingAccumulation)tuple16=true;
                    std::cout<<"coop_m="<<x.MSize<<" coop_n="<<x.NSize<<" coop_k="<<x.KSize
                      <<" coop_a="<<x.AType<<" coop_b="<<x.BType<<" coop_c="<<x.CType<<" coop_result="<<x.ResultType<<" coop_scope="<<x.scope<<"\n";
                }
            }
        }else std::cout<<"cooperative_matrix_feature=0 cooperative_matrix_enabled=0\n";
        if(enableMatrix){
            req(api>=VK_API_VERSION_1_2&&coopExt&&tuple16&&nativeHalf&&(requestedSubgroup==32||requestedSubgroup==64),"Matrix path unavailable: exact tuple/features");
            VkPhysicalDeviceCooperativeMatrixPropertiesKHR mp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR};
            VkPhysicalDeviceProperties2 pp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};pp.pNext=&mp;vkGetPhysicalDeviceProperties2(phys,&pp);
            VkPhysicalDeviceFeatures2 ff{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            ff.pNext=&matrixFeature;matrixFeature.pNext=&storage16;storage16.pNext=&memoryModel;vkGetPhysicalDeviceFeatures2(phys,&ff);
            req(matrixFeature.cooperativeMatrix&&storage16.storageBuffer16BitAccess&&memoryModel.vulkanMemoryModel
                &&(mp.cooperativeMatrixSupportedStages&VK_SHADER_STAGE_COMPUTE_BIT),"Matrix path unavailable: storage/memory model/stage");
            matrixFeature.cooperativeMatrixRobustBufferAccess=VK_FALSE;
            storage16.uniformAndStorageBuffer16BitAccess=VK_FALSE;storage16.storagePushConstant16=VK_FALSE;storage16.storageInputOutput16=VK_FALSE;
            memoryModel.vulkanMemoryModelDeviceScope=VK_FALSE;memoryModel.vulkanMemoryModelAvailabilityVisibilityChains=VK_FALSE;
            memoryModel.pNext=const_cast<void*>(di.pNext);di.pNext=&matrixFeature;
            enabled.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
#ifdef VK_KHR_shader_bfloat16
            if(requestedFormat==1){
                req(std::any_of(ex.begin(),ex.end(),[](const auto& x){return std::strcmp(x.extensionName,VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME)==0;}),"Matrix path unavailable: BF16 extension");
                VkPhysicalDeviceFeatures2 qf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};qf.pNext=&bf;vkGetPhysicalDeviceFeatures2(phys,&qf);
                req(bf.shaderBFloat16Type&&bf.shaderBFloat16CooperativeMatrix,"Matrix path unavailable: BF16 feature");
                bf.shaderBFloat16DotProduct=VK_FALSE;bf.pNext=const_cast<void*>(di.pNext);di.pNext=&bf;enabled.push_back(VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME);
            }
#endif
#ifdef VK_EXT_shader_float8
            if(requestedFormat==2){
                req(std::any_of(ex.begin(),ex.end(),[](const auto& x){return std::strcmp(x.extensionName,VK_EXT_SHADER_FLOAT8_EXTENSION_NAME)==0;}),"Matrix path unavailable: FP8 extension");
                VkPhysicalDeviceFeatures2 qf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};qf.pNext=&fp8;vkGetPhysicalDeviceFeatures2(phys,&qf);
                req(fp8.shaderFloat8&&fp8.shaderFloat8CooperativeMatrix,"Matrix path unavailable: FP8 feature");
                fp8.pNext=const_cast<void*>(di.pNext);di.pNext=&fp8;enabled.push_back(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME);
            }
#endif
            di.enabledExtensionCount=U(enabled.size());di.ppEnabledExtensionNames=enabled.data();
            matrixEnabled=true;matrixFormat=requestedFormat;matrixDepth=requestedDepth;std::cout<<"matrix_execution_opt_in=1\n";
        }
#else
        req(!enableMatrix,"Matrix path unavailable: Vulkan headers");
        std::cout<<"cooperative_matrix_probe=header_unavailable cooperative_matrix_enabled=0\n";
#endif
        std::cout<<"native_fp16_available="<<nativeHalf<<" device_id="<<prop.deviceID<<" api_version="<<prop.apiVersion<<" subgroup_size="<<subgroup.subgroupSize<<" max_shared_bytes="<<l.maxComputeSharedMemorySize<<" timestamp_bits="<<bits<<"\n";
        ck(vkCreateDevice(phys,&di,nullptr,&dev),"device");vkGetDeviceQueue(dev,q,0,&queue);
        VkPipelineCacheCreateInfo pc{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
        std::vector<char> initial;
        if(!cachePath.empty()){
            std::ifstream file(cachePath,std::ios::binary|std::ios::ate);
            if(file){auto n=file.tellg();
                if(n>=std::streamoff(sizeof(VkPipelineCacheHeaderVersionOne))&&n<=64*1024*1024){
                    initial.resize(size_t(n));file.seekg(0);file.read(initial.data(),n);
                    VkPipelineCacheHeaderVersionOne h{};std::memcpy(&h,initial.data(),sizeof(h));
                    if(!file||h.headerSize<sizeof(h)||h.headerSize>initial.size()||h.headerVersion!=VK_PIPELINE_CACHE_HEADER_VERSION_ONE||h.vendorID!=prop.vendorID||h.deviceID!=prop.deviceID||std::memcmp(h.pipelineCacheUUID,prop.pipelineCacheUUID,VK_UUID_SIZE))initial.clear();
                }
            }
        }
        pc.initialDataSize=initial.size();pc.pInitialData=initial.empty()?nullptr:initial.data();
        auto cacheResult=vkCreatePipelineCache(dev,&pc,nullptr,&pipelineCache);
        bool cacheLoaded=!initial.empty()&&cacheResult==VK_SUCCESS;
        if(cacheResult!=VK_SUCCESS&&!initial.empty()){pc.initialDataSize=0;pc.pInitialData=nullptr;cacheResult=vkCreatePipelineCache(dev,&pc,nullptr,&pipelineCache);}
        ck(cacheResult,"pipeline cache");if(!cachePath.empty())std::cout<<"pipeline_cache_loaded="<<cacheLoaded<<"\n";
        VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};pi.queueFamilyIndex=q;pi.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;ck(vkCreateCommandPool(dev,&pi,nullptr,&pool),"pool");
        VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};ca.commandPool=pool;ca.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ca.commandBufferCount=1;ck(vkAllocateCommandBuffers(dev,&ca,&cmd),"command");
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};ck(vkCreateFence(dev,&fi,nullptr,&fence),"fence");
        if(bits){VkQueryPoolCreateInfo qp{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};qp.queryType=VK_QUERY_TYPE_TIMESTAMP;qp.queryCount=2;ck(vkCreateQueryPool(dev,&qp,nullptr,&query),"query");}
        layoutBindings=l.maxPerStageDescriptorStorageBuffers>=5&&l.maxDescriptorSetStorageBuffers>=5?5u:4u;
        std::array<VkDescriptorSetLayoutBinding,5> bs{};for(U i=0;i<5;++i)bs[i]={i,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};dl.bindingCount=layoutBindings;dl.pBindings=bs.data();ck(vkCreateDescriptorSetLayout(dev,&dl,nullptr,&dsl),"layout");
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,32};VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};pli.setLayoutCount=1;pli.pSetLayouts=&dsl;pli.pushConstantRangeCount=1;pli.pPushConstantRanges=&range;ck(vkCreatePipelineLayout(dev,&pli,nullptr,&pl),"pipeline layout");
        persistentDescriptors=retainDescriptors;graphDescriptors=graphMode;descriptorCapacity=graphMode?8192u:retainDescriptors?4096u:256u;
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,descriptorCapacity*5};VkDescriptorPoolCreateInfo pd{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};pd.maxSets=descriptorCapacity;pd.poolSizeCount=1;pd.pPoolSizes=&ps;ck(vkCreateDescriptorPool(dev,&pd,nullptr,&dp),"descriptor pool");
        const char* names[]={"gemm_rect.spv","pack.spv","neural.spv","gemm_half.spv","train.spv","gemm_tuned16.spv","gemm_tuned32.spv","gemm_tuned16_half.spv","gemm_tuned32_half.spv","gemm_tuned64.spv","gemm_tuned64_half.spv","stream_scalar.spv","stream_vector.spv","gemm_depth8.spv","gemm_depth8_half.spv","gemm_depth32.spv","gemm_depth32_half.spv","gemm_vector16.spv"};
        for(U i=0;i<(tuned?18u:5u);++i){
            if((i==3||i==7||i==8||i==10||i==14||i==16)&&!nativeHalf)continue;
            if(i>=5&&i<=8&&l.maxComputeSharedMemorySize<4288)continue;
            if((i==9||i==10)&&l.maxComputeSharedMemorySize<6464)continue;
            if((i==13||i==14)&&l.maxComputeSharedMemorySize<2208)continue;
            if((i==15||i==16)&&l.maxComputeSharedMemorySize<8448)continue;
            if(i==17&&l.maxComputeSharedMemorySize<4288)continue;std::ifstream f(dir/names[i],std::ios::binary|std::ios::ate);req(bool(f),"Cannot open shader");
            std::streamoff len=f.tellg();req(len>0&&len%4==0&&len<=16*1024*1024,"Invalid shader length");std::vector<U> code(size_t(len)/4);f.seekg(0);req(bool(f.read(reinterpret_cast<char*>(code.data()),len)),"Shader read");req(code[0]==0x07230203u,"Shader magic");
            VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};si.codeSize=code.size()*4;si.pCode=code.data();VkShaderModule sm{};ck(vkCreateShaderModule(dev,&si,nullptr,&sm),"module");
            VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};ci.layout=pl;ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=sm;ci.stage.pName="main";
            VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT required{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT};required.requiredSubgroupSize=requestedSubgroup;
            if(requestedSubgroup&&(i==0||i==3||(i>=5&&i<=10)||i>=13))ci.stage.pNext=&required;
            auto r=vkCreateComputePipelines(dev,pipelineCache,1,&ci,nullptr,&pipes[i]);vkDestroyShaderModule(dev,sm,nullptr);ck(r,"pipeline");}
        stage=alloc(staging,true,cachedStage);std::cout<<"staging_host_cached="<<bool(mem.memoryTypes[bufs[stage].memoryType].propertyFlags&VK_MEMORY_PROPERTY_HOST_CACHED_BIT)<<"\n";
    }
    // Apex loads only requested candidates, leaving the existing runtime unchanged.
    bool loadApex(const std::filesystem::path& dir,U config,U precision){
        req(config<36&&precision<3,"Invalid Apex configuration");
        bool ping=config>=18;U base=config%18;
        U depth=8u<<(base/6),wy=4u<<((base/2)%3),sw=base%2;
        U slot=ping?73+precision*18+base:18+precision*18+base;
        if(pipes[slot])return true;
        auto l=prop.limits;
        if((precision==2&&!nativeHalf)||8*wy>l.maxComputeWorkGroupInvocations||wy>l.maxComputeWorkGroupSize[1]
           ||4*(ping?2:1)*(32*(depth+1)+depth*33)>l.maxComputeSharedMemorySize)return false;
        auto name=std::string(ping?"apex_ping_d":"apex_d")+std::to_string(depth)+"_y"+std::to_string(wy)+"_s"+std::to_string(sw)+"_p"+std::to_string(precision)+".spv";
        std::ifstream f(dir/name,std::ios::binary|std::ios::ate);req(bool(f),"Missing Apex shader");
        std::streamoff len=f.tellg();req(len>0&&len%4==0&&len<=16*1024*1024,"Invalid shader length");
        std::vector<U> code(size_t(len)/4);f.seekg(0);req(bool(f.read(reinterpret_cast<char*>(code.data()),len)),"Shader read");req(code[0]==0x07230203u,"Shader magic");
        VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};si.codeSize=code.size()*4;si.pCode=code.data();VkShaderModule sm{};
        ck(vkCreateShaderModule(dev,&si,nullptr,&sm),"Apex module");
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};ci.layout=pl;ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=sm;ci.stage.pName="main";
        auto r=vkCreateComputePipelines(dev,pipelineCache,1,&ci,nullptr,&pipes[slot]);vkDestroyShaderModule(dev,sm,nullptr);
        ck(r,"Apex pipeline");return true;
    }
    void apexGemm(size_t a,size_t b,size_t c,size_t bias,U m,U n,U k,U flags,U config,U precision){
        req(config<36&&precision<3&&m&&n&&k&&flags<=7&&bool(flags&1)==bool(precision),"Invalid Apex shape/precision");
        U align=precision?8u:4u;req(n%align==0&&k%align==0,"Apex requires aligned row strides");
        auto bytes=[&](uint64_t elements){return elements*(precision?2u:4u);};
        req(bufs.at(a).size>=bytes(uint64_t(m)*k)&&bufs.at(b).size>=bytes(uint64_t(k)*n)
           &&bufs.at(c).size>=uint64_t(m)*n*4&&(!(flags&2)||bufs.at(bias).size>=uint64_t(n)*4),"Apex buffer size");
        dispatch(config>=18?73+precision*18+config%18:18+precision*18+config,{a,b,c,bias},{m,n,k,flags},(n+31)/32,(m+31)/32);
    }
    void loadMatrix(const std::filesystem::path& dir,U wave){
        req(matrixEnabled&&(wave==32||wave==64),"Matrix path unavailable: not enabled");
        auto name=matrixFormat?("apex_matrix_low_f"+std::to_string(matrixFormat)+"_d"+std::to_string(matrixDepth)+"_w"+std::to_string(wave)+".spv"):("apex_matrix_w"+std::to_string(wave)+".spv");
        std::ifstream f(dir/name,std::ios::binary|std::ios::ate);
        req(bool(f),"Matrix path unavailable: shader compiler");
        std::streamoff len=f.tellg();req(len>0&&len%4==0&&len<=16*1024*1024,"Invalid matrix shader");
        std::vector<U> code(size_t(len)/4);f.seekg(0);req(bool(f.read(reinterpret_cast<char*>(code.data()),len))&&code[0]==0x07230203u,"Matrix shader read");
        VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};si.codeSize=code.size()*4;si.pCode=code.data();VkShaderModule sm{};
        ck(vkCreateShaderModule(dev,&si,nullptr,&sm),"Matrix module");
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT required{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT};required.requiredSubgroupSize=wave;
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};ci.layout=pl;ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=sm;ci.stage.pName="main";ci.stage.pNext=&required;
        ci.stage.flags=VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT;
        auto r=vkCreateComputePipelines(dev,pipelineCache,1,&ci,nullptr,&pipes[72]);vkDestroyShaderModule(dev,sm,nullptr);ck(r,"Matrix pipeline");
    }
    void matrixGemm(size_t a,size_t b,size_t c,U m,U n,U k,U flags=0){
        req(matrixEnabled&&m&&n&&k&&m%16==0&&n%16==0&&k%matrixDepth==0&&flags<=3&&(!flags||matrixFormat==0),"Matrix alignment");
        req(bufs.at(a).size>=uint64_t(m)*k*(matrixFormat==2?1:2)&&bufs.at(b).size>=uint64_t(k)*n*(matrixFormat==2?1:2)&&bufs.at(c).size>=uint64_t(m)*n*4,"Matrix buffer size");
        dispatch(72,{a,b,c,a},{m,n,k,flags},n/16,m/16);
    }
    void loadExtra(const std::filesystem::path& dir,U slot,const char* name){
        req(slot>=127&&slot<pipes.size(),"Invalid extra slot");if(pipes[slot])return;
        std::ifstream f(dir/name,std::ios::binary|std::ios::ate);req(bool(f),"Missing extra shader");
        std::streamoff len=f.tellg();req(len>0&&len%4==0&&len<=16*1024*1024,"Invalid shader length");
        std::vector<U> code(size_t(len)/4);f.seekg(0);req(bool(f.read(reinterpret_cast<char*>(code.data()),len))&&code[0]==0x07230203u,"Extra shader read");
        VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};si.codeSize=code.size()*4;si.pCode=code.data();VkShaderModule sm{};
        ck(vkCreateShaderModule(dev,&si,nullptr,&sm),"Extra module");
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};ci.layout=pl;ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=sm;ci.stage.pName="main";
        auto r=vkCreateComputePipelines(dev,pipelineCache,1,&ci,nullptr,&pipes[slot]);vkDestroyShaderModule(dev,sm,nullptr);ck(r,"Extra pipeline");
    }
    // Loads an arbitrary SPIR-V file into an extra slot, optionally with a required
    // subgroup size (wave32/wave64 on RDNA). Returns false if the device cannot honour it.
    bool loadVariant(const std::filesystem::path& file,U slot,U subgroup=0){
        req(slot>=161&&slot<pipes.size(),"Invalid variant slot");
        if(pipes[slot]){vkDeviceWaitIdle(dev);vkDestroyPipeline(dev,pipes[slot],nullptr);pipes[slot]=VK_NULL_HANDLE;}
        if(subgroup&&!(subgroupControl&&subgroup>=subgroupMin&&subgroup<=subgroupMax))return false;
        std::ifstream f(file,std::ios::binary|std::ios::ate);req(bool(f),"Missing variant shader");
        std::streamoff len=f.tellg();req(len>0&&len%4==0&&len<=16*1024*1024,"Invalid shader length");
        std::vector<U> code(size_t(len)/4);f.seekg(0);req(bool(f.read(reinterpret_cast<char*>(code.data()),len))&&code[0]==0x07230203u,"Variant shader read");
        VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};si.codeSize=code.size()*4;si.pCode=code.data();VkShaderModule sm{};
        ck(vkCreateShaderModule(dev,&si,nullptr,&sm),"Variant module");
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};ci.layout=pl;ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=sm;ci.stage.pName="main";
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT required{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT};required.requiredSubgroupSize=subgroup;
        if(subgroup)ci.stage.pNext=&required;
        auto r=vkCreateComputePipelines(dev,pipelineCache,1,&ci,nullptr,&pipes[slot]);vkDestroyShaderModule(dev,sm,nullptr);
        if(r!=VK_SUCCESS){pipes[slot]=VK_NULL_HANDLE;return false;}return true;
    }
    void splitGemm(size_t a,size_t b,size_t scratch,size_t c,size_t bias,U m,U n,U k,U splits,U flags){
        req(m&&n&&k&&splits>=2&&splits<=16&&splits<=k&&(flags==0||flags==2||flags==6),"Invalid split-K");
        auto sz=[&](size_t id){return bufs.at(id).size;};
        req(sz(a)>=uint64_t(m)*k*4&&sz(b)>=uint64_t(k)*n*4&&sz(scratch)>=uint64_t(m)*n*splits*4&&sz(c)>=uint64_t(m)*n*4&&(!(flags&2)||sz(bias)>=uint64_t(n)*4),"Split-K buffers");
        dispatch(127,{a,b,scratch,bias},{m,n,k,splits},(n+7)/8,((m+7)/8)*splits);
        barrier();
        dispatch(128,{scratch,scratch,c,bias},{m,n,k,splits|((flags&2)?256u:0u)|((flags&4)?512u:0u)},(n+7)/8,(m+7)/8);
    }
    void lowGemm(size_t a,size_t b,size_t c,U m,U n,U k,bool fp8){
        auto need=[&](uint64_t x){return ((x+(fp8?3:1))/(fp8?4:2))*4;};
        req(m&&n&&k&&bufs.at(a).size>=need(uint64_t(m)*k)&&bufs.at(b).size>=need(uint64_t(k)*n)&&bufs.at(c).size>=uint64_t(m)*n*4,"Low precision buffers");
        dispatch(129,{a,b,c,a},{m,n,k,U(fp8)},(n+7)/8,(m+7)/8);
    }
    void backwardOp(size_t a,size_t b,size_t c,U m,U n,U k,U mode){
        auto bytes=uint64_t(m)*n*4;
        req(m&&n&&mode<=3&&bytes<=uint64_t(UINT32_MAX-63)*4&&bufs.at(a).size>=bytes&&bufs.at(c).size>=bytes
            &&(mode==0||bufs.at(b).size>=bytes)&&(mode>1||(m==n&&k)),"Invalid backward op");
        dispatch(130,{a,b,c,a},{m,n,k,mode},U((uint64_t(m)*n+63)/64));
    }
    // Apex Tech V3 register-blocked GEMM family (pipelines 152-159).
    struct V3Shape{U bm,bn,split;const char* name;};
    static constexpr U kV3Configs=7;
    static V3Shape v3Shape(U config){
        static const V3Shape shapes[kV3Configs]={{64,64,1,"apex_v3_gemm_64x64.spv"},{128,64,1,"apex_v3_gemm_128x64.spv"},{64,128,1,"apex_v3_gemm_64x128.spv"},{128,128,1,"apex_v3_gemm_128x128.spv"},{32,32,1,"apex_v3_gemm_32x32.spv"},{64,64,4,"apex_v3_gemm_64x64_s4.spv"},{128,64,4,"apex_v3_gemm_128x64_s4.spv"}};
        req(config<kV3Configs,"Invalid V3 GEMM configuration");return shapes[config];
    }
    bool supportsV3Gemm()const{auto& l=prop.limits;return l.maxComputeWorkGroupInvocations>=256&&l.maxComputeWorkGroupSize[0]>=16&&l.maxComputeWorkGroupSize[1]>=16&&l.maxComputeSharedMemorySize>=16384;}
    // Loads every V3 pipeline the device can run. Returns the number of GEMM configurations available.
    U loadV3(const std::filesystem::path& dir){
        if(!supportsV3Gemm())return 0;U count=0;
        for(U c=0;c<kV3Configs;++c){loadExtra(dir,152+c,v3Shape(c).name);++count;}
        loadExtra(dir,159,"apex_v3_split_reduce.spv");return count;
    }
    bool hasV3(U config)const{return config<kV3Configs&&pipes[152+config]&&(v3Shape(config).split==1||pipes[159]);}
    static bool v3Aligned(U m,U n,U k,U flags){return n%4==0&&((flags&1)?m%4==0:k%4==0)&&((flags&2)?k%4==0:true);}
    uint64_t v3Scratch(U config,U m,U n)const{return uint64_t(v3Shape(config).split)*m*n;}
    void v3Gemm(size_t a,size_t b,size_t c,size_t bias,U m,U n,U k,U flags,U config,size_t scratch=0){
        auto shape=v3Shape(config);auto sz=[&](size_t i){return bufs.at(i).size/4;};
        req(hasV3(config)&&m&&n&&k&&flags<=7&&v3Aligned(m,n,k,flags),"V3 GEMM shape or alignment");
        req(sz(a)>=uint64_t(m)*k&&sz(b)>=uint64_t(n)*k&&sz(c)>=uint64_t(m)*n&&(!(flags&4)||sz(bias)>=n),"V3 GEMM buffers");
        U rows=(m+shape.bm-1)/shape.bm,cols=(n+shape.bn-1)/shape.bn;
        if(shape.split==1){dispatch(152+config,{a,b,c,bias},{m,n,k,flags},cols,rows);return;}
        req(scratch&&scratch!=c&&sz(scratch)>=v3Scratch(config,m,n)&&k>=shape.split,"V3 split-K scratch");
        dispatch(152+config,{a,b,scratch,bias},{m,n,k,flags&3},cols,rows*shape.split);computeBarrier();
        dispatch(159,{scratch,scratch,c,bias},{m,n,shape.split,flags&4},v2Groups(uint64_t(m)*n/4));
    }
    // Apex Tech V3.1 packed-FP16 GEMM (pipelines 162-167). Even configs accumulate in FP32
    // (v_fma_mix_f32 on gfx1010); odd configs accumulate packed FP16 (v_pk_fma_f16) and fold
    // into FP32 every 16 K steps. Inputs are packed binary16 pairs, output FP32.
    struct HalfShape{U bm,bn;bool f16acc;const char* name;};
    static constexpr U kHalfConfigs=6;
    static HalfShape halfShape(U config){
        static const HalfShape shapes[kHalfConfigs]={{128,128,false,"apex_v31_f16_128x128_acc32.spv"},{128,128,true,"apex_v31_f16_128x128_acc16.spv"},{128,64,false,"apex_v31_f16_128x64_acc32.spv"},{128,64,true,"apex_v31_f16_128x64_acc16.spv"},{64,64,false,"apex_v31_f16_64x64_acc32.spv"},{64,64,true,"apex_v31_f16_64x64_acc16.spv"}};
        req(config<kHalfConfigs,"Invalid V3.1 FP16 configuration");return shapes[config];
    }
    // Requires the shaderFloat16 feature (enabled by init when exposed) and V3 workgroup limits.
    U loadV31Half(const std::filesystem::path& dir){
        if(!nativeHalf||!supportsV3Gemm())return 0;
        for(U c=0;c<kHalfConfigs;++c)loadExtra(dir,162+c,halfShape(c).name);
        return kHalfConfigs;
    }
    bool hasV31Half(U config)const{return config<kHalfConfigs&&pipes[162+config];}
    void v31HalfGemm(size_t a,size_t b,size_t c,size_t bias,U m,U n,U k,U flags,U config){
        auto shape=halfShape(config);auto words=[&](size_t i){return bufs.at(i).size/4;};
        req(hasV31Half(config)&&m&&n&&k&&flags<=7&&v3Aligned(m,n,k,flags),"V3.1 FP16 GEMM shape or alignment");
        req(words(a)*2>=uint64_t(m)*k&&words(b)*2>=uint64_t(n)*k&&words(c)>=uint64_t(m)*n&&(!(flags&4)||words(bias)>=n),"V3.1 FP16 GEMM buffers");
        dispatch(162+config,{a,b,c,bias},{m,n,k,flags},(n+shape.bn-1)/shape.bn,(m+shape.bm-1)/shape.bm);
    }
    // Apex Tech V4.2 Phoenix GEMM V5 (pipelines 171-198), same interface as V3.1 FP16.
    // Table generated by tools/phoenix_kernels.py; fold==0 means FP32 accumulation.
    struct V5Shape{U bm,bn,bk,fold,threads;bool experimental;const char* name;};
    static constexpr V5Shape kV5Table[]={
#include "phoenix_v5_table.inc"
    };
    static constexpr U kV5Configs=U(sizeof(kV5Table)/sizeof(kV5Table[0]));
    static_assert(kV5Configs<=28,"V5 slots 171-198");
    static const V5Shape& v5Shape(U config){req(config<kV5Configs,"Invalid Phoenix V5 configuration");return kV5Table[config];}
    static int v5Find(const std::string& spvName){for(U i=0;i<kV5Configs;++i)if(spvName==kV5Table[i].name)return int(i);return -1;}
    bool v5Launchable(U config)const{auto& s=kV5Table[config];auto& l=prop.limits;U lds=s.bk*(s.bm+s.bn)/4*8;
        return nativeHalf&&s.threads<=l.maxComputeWorkGroupInvocations&&l.maxComputeWorkGroupSize[0]>=16&&l.maxComputeWorkGroupSize[1]>=16&&lds<=l.maxComputeSharedMemorySize;}
    U loadV5Half(const std::filesystem::path& dir,bool experimental){
        U loaded=0;for(U c=0;c<kV5Configs;++c){if(kV5Table[c].experimental&&!experimental)continue;if(!v5Launchable(c))continue;
            if(!std::filesystem::exists(dir/kV5Table[c].name)){std::cout<<"phoenix_v5_missing="<<kV5Table[c].name<<"\n";continue;}
            loadExtra(dir,171+c,kV5Table[c].name);++loaded;}
        return loaded;
    }
    bool hasV5(U config)const{return config<kV5Configs&&pipes[171+config];}
    void v5HalfGemm(size_t a,size_t b,size_t c,size_t bias,U m,U n,U k,U flags,U config){
        auto& shape=v5Shape(config);auto words=[&](size_t i){return bufs.at(i).size/4;};
        req(hasV5(config)&&m&&n&&k&&flags<=7&&v3Aligned(m,n,k,flags),"Phoenix V5 GEMM shape or alignment");
        req(words(a)*2>=uint64_t(m)*k&&words(b)*2>=uint64_t(n)*k&&words(c)>=uint64_t(m)*n&&(!(flags&4)||words(bias)>=n),"Phoenix V5 GEMM buffers");
        dispatch(171+config,{a,b,c,bias},{m,n,k,flags},(n+shape.bn-1)/shape.bn,(m+shape.bm-1)/shape.bm);
    }
    // Persistent host-visible buffer for in-graph readback: the graph copies results here and
    // the host reads the mapping after the replay fence, with no extra submission. Prefers a
    // host-cached type: on large-ReBAR devices the first host-visible match can be the BAR
    // window, where uncached CPU reads run an order of magnitude below system RAM.
    size_t hostBuffer(VkDeviceSize bytes){return alloc(bytes,true,true);}
    bool bufferHostCached(size_t id)const{auto& b=bufs.at(id);return b.memoryType<mem.memoryTypeCount&&(mem.memoryTypes[b.memoryType].propertyFlags&VK_MEMORY_PROPERTY_HOST_CACHED_BIT)!=0;}
    const void* mapped(size_t id)const{req(bufs.at(id).map!=nullptr,"Buffer not host mapped");return bufs.at(id).map;}
    void copyToHost(size_t src,size_t dst,VkDeviceSize dstOffset){
        auto& a=bufs.at(src);req(src!=dst&&bufs.at(dst).map&&dstOffset<=bufs.at(dst).size&&a.size<=bufs.at(dst).size-dstOffset,"Host readback range");
        barrier();VkBufferCopy region{0,dstOffset,a.size};vkCmdCopyBuffer(cmd,a.b,bufs[dst].b,1,&region);
        barrier(VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_HOST_READ_BIT);
    }
    void copyRange(size_t src,VkDeviceSize srcOffset,size_t dst,VkDeviceSize dstOffset,VkDeviceSize bytes){
        req(src!=dst&&srcOffset<=bufs.at(src).size&&bytes<=bufs.at(src).size-srcOffset&&dstOffset<=bufs.at(dst).size&&bytes<=bufs.at(dst).size-dstOffset,"Copy range");
        VkBufferCopy region{srcOffset,dstOffset,bytes};vkCmdCopyBuffer(cmd,bufs[src].b,bufs[dst].b,1,&region);
    }
    VkDeviceSize bufferBytes(size_t id)const{return bufs.at(id).size;}
    // Discards recorded graphs (precision fallback or kernel change). Descriptor sets stay pinned.
    void clearGraphs(){if(graphs.empty())return;vkDeviceWaitIdle(dev);for(auto& g:graphs)vkFreeCommandBuffers(dev,pool,1,&g.second);graphs.clear();std::cout<<"graph_invalidated=1\n";}
    // Non-blocking transfer slots used by Checkpoint Engine V3: record copies, submit with a
    // fence, poll later. One host thread owns the queue; slots never touch the main command buffer.
    struct TransferSlot{VkCommandBuffer cmd{};VkFence fence{};bool pending=false;};
    std::array<TransferSlot,2> transfers{};
    void transferBegin(U slot){auto& t=transfers.at(slot);req(!t.pending,"Transfer slot busy");
        if(!t.cmd){VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};ca.commandPool=pool;ca.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ca.commandBufferCount=1;ck(vkAllocateCommandBuffers(dev,&ca,&t.cmd),"transfer command");VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};ck(vkCreateFence(dev,&fi,nullptr,&t.fence),"transfer fence");}
        ck(vkResetCommandBuffer(t.cmd,0),"transfer reset");VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};bi.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;ck(vkBeginCommandBuffer(t.cmd,&bi),"transfer begin");
        VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;b.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT;vkCmdPipelineBarrier(t.cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&b,0,nullptr,0,nullptr);}
    void transferCopy(U slot,size_t src,VkDeviceSize srcOffset,size_t dst,VkDeviceSize dstOffset,VkDeviceSize bytes){
        auto& t=transfers.at(slot);req(src!=dst&&srcOffset<=bufs.at(src).size&&bytes<=bufs.at(src).size-srcOffset&&dstOffset<=bufs.at(dst).size&&bytes<=bufs.at(dst).size-dstOffset,"Transfer range");
        VkBufferCopy region{srcOffset,dstOffset,bytes};vkCmdCopyBuffer(t.cmd,bufs[src].b,bufs[dst].b,1,&region);}
    void transferSubmit(U slot){auto& t=transfers.at(slot);
        VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};b.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;b.dstAccessMask=VK_ACCESS_HOST_READ_BIT|VK_ACCESS_MEMORY_READ_BIT;vkCmdPipelineBarrier(t.cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT|VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,0,1,&b,0,nullptr,0,nullptr);
        ck(vkEndCommandBuffer(t.cmd),"transfer end");ck(vkResetFences(dev,1,&t.fence),"transfer fence reset");VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};si.commandBufferCount=1;si.pCommandBuffers=&t.cmd;ck(vkQueueSubmit(queue,1,&si,t.fence),"transfer submit");t.pending=true;}
    bool transferDone(U slot,bool wait){auto& t=transfers.at(slot);if(!t.pending)return true;
        if(wait){ck(vkWaitForFences(dev,1,&t.fence,VK_TRUE,UINT64_MAX),"transfer wait");}
        else{auto r=vkGetFenceStatus(dev,t.fence);if(r==VK_NOT_READY)return false;ck(r,"transfer status");}
        t.pending=false;return true;}
    bool transferPending(U slot)const{return transfers.at(slot).pending;}
    // Allocation that reports failure instead of throwing (checkpoint snapshot buffers are optional).
    size_t tryFloats(size_t n){try{return floats(n);}catch(const std::exception& ex){std::cout<<"optional_allocation_failed bytes="<<n*4<<" reason=\""<<ex.what()<<"\"\n";return SIZE_MAX;}}
    // Driver-reported budget and usage of device-local heaps (VK_EXT_memory_budget), -1 if unavailable.
    std::array<int64_t,2> deviceLocalBudget()const{
        if(!memoryBudget||!physical)return {-1,-1};
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};props.pNext=&budget;
        vkGetPhysicalDeviceMemoryProperties2(physical,&props);int64_t b=0,u=0;
        for(U i=0;i<props.memoryProperties.memoryHeapCount;++i)if(props.memoryProperties.memoryHeaps[i].flags&VK_MEMORY_HEAP_DEVICE_LOCAL_BIT){b+=int64_t(budget.heapBudget[i]);u+=int64_t(budget.heapUsage[i]);}
        return {b,u};
    }
    VkDeviceSize allocatedBytes()const{return allocated;}
    VkDeviceSize allocationLimitBytes()const{return allocationLimit;}
    std::array<uint64_t,3> arenaStats()const{uint64_t size=0,used=0;for(auto& a:arenas){size+=a.size;used+=a.used;}return {uint64_t(arenas.size()),size,used};}
    void v2Gemm(size_t a,size_t b,size_t c,size_t bias,U m,U n,U k,U flags,bool optimized=true){
        auto sz=[&](size_t i){return bufs.at(i).size/4;};
        req(m&&n&&k&&flags<=7&&sz(a)>=uint64_t(m)*k&&sz(b)>=uint64_t(n)*k&&sz(c)>=uint64_t(m)*n&&(!(flags&4)||sz(bias)>=n),"V2 GEMM shape");
        bool aligned=n%4==0&&((flags&1)?m%4==0:k%4==0)&&((flags&2)?k%4==0:true);
        if(optimized&&!(flags&3)&&n%4==0&&k%4==0&&hasVariant(6))
            gemm(a,b,c,bias,m,n,k,(flags&4)?2u:0u,false,6);
        else dispatch(optimized&&aligned&&pipes[135]?135u:132u,{a,b,c,bias},{m,n,k,flags},(n+31)/32,(m+31)/32);
    }
    void v2Attention(size_t a,size_t b,size_t c,U batch,U sequence,U width,U heads,U mode,bool fast=false){
        req(batch&&sequence&&width&&heads&&heads<=65535&&width%heads==0&&mode<=7,"V2 attention shape");
        uint64_t x=uint64_t(batch)*sequence*width,p=uint64_t(batch)*heads*sequence*sequence;
        auto sz=[&](size_t i){return bufs.at(i).size/4;};
        bool soft=mode==1||mode==5,score=mode==0||mode==3;
        req(x<=UINT32_MAX&&p<=UINT32_MAX&&sz(a)>=(soft||(!score&&mode!=0)?p:x)&&sz(c)>=(soft||score?p:x),"V2 attention buffers");
        req(sz(b)>=(mode==5?p:mode==1?1:x),"V2 attention input");
        U groups=soft?U(p/sequence):U(std::min<uint64_t>(4096,((score?p:x)+63)/64));
        if(fast&&score&&pipes[137])dispatch(137,{a,b,c,a},{batch,sequence,width,(heads<<16)|mode},(sequence+7)/8,((sequence+7)/8)*batch*heads);
        else if(fast&&!soft&&!score&&pipes[141])dispatch(141,{a,b,c,a},{batch,sequence,width,(heads<<16)|mode},(width/heads+7)/8,((sequence+7)/8)*batch*heads);
        else dispatch(134,{a,b,c,a},{batch,sequence,width,(heads<<16)|mode},groups);
    }
    uint64_t v2Allocated()const{return allocated;}
    uint64_t v2BufferBytes(size_t id)const{return bufs.at(id).size;}
    void setArena(bool on){useArena=on;}
    // Must precede init(): enables the subgroup-size-control feature so loadVariant can request wave32/wave64.
    void allowVariantSubgroups(){req(!dev,"Set before initialization");enableVariantSubgroups=true;}
    void setPipelineCachePath(const std::filesystem::path& p){req(!dev,"Set cache path before initialization");cachePath=p;}
    void savePipelineCache(){
        if(cachePath.empty())return;
        try{
            size_t n=0;ck(vkGetPipelineCacheData(dev,pipelineCache,&n,nullptr),"cache size");
            req(n>=sizeof(VkPipelineCacheHeaderVersionOne)&&n<=64*1024*1024,"Cache size limit");
            std::vector<char> data(n);ck(vkGetPipelineCacheData(dev,pipelineCache,&n,data.data()),"cache data");
            auto temp=cachePath;temp+=".partial";if(cachePath.has_parent_path())std::filesystem::create_directories(cachePath.parent_path());
            std::ofstream out(temp,std::ios::binary|std::ios::trunc);out.write(data.data(),n);out.close();req(bool(out),"Cache write");
            std::error_code ec;std::filesystem::rename(temp,cachePath,ec);
            if(ec){std::filesystem::remove(cachePath,ec);ec.clear();std::filesystem::rename(temp,cachePath,ec);if(ec)throw std::runtime_error(ec.message());}
            std::cout<<"pipeline_cache_saved=1\n";
        }catch(const std::exception& ex){std::cerr<<"Pipeline cache not saved: "<<ex.what()<<"\n";}
    }
    void setAllocationLimit(uint64_t bytes){req(bytes>=allocated,"Allocation budget below committed bytes");allocationLimit=bytes;}
    U v2Groups(uint64_t count,U group=64)const{return U(std::min<uint64_t>({(count+group-1)/group,4096,prop.limits.maxComputeWorkGroupCount[0]}));}
    void setDescriptorReuse(bool on){reuseDescriptors=on;}
    uint64_t submissionCount()const{return syncSubmissions;}
    uint64_t descriptorHitCount()const{return descriptorHits;}
    uint64_t descriptorAllocationCount()const{return descriptorAllocations;}
    void setGpuProfiling(bool enabled){profileGpu=enabled&&query;}
    void setKernelProfiling(bool enabled){
        profileKernels=enabled&&bits;if(profileKernels&&!kernelQuery){VkQueryPoolCreateInfo qp{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};qp.queryType=VK_QUERY_TYPE_TIMESTAMP;qp.queryCount=2048;ck(vkCreateQueryPool(dev,&qp,nullptr,&kernelQuery),"kernel timestamp pool");}
        if(enabled)std::cout<<"kernel_profiling_active="<<profileKernels<<"\n";
    }
    void kernelReport()const{for(const auto& x:kernelTotals)std::cout<<"kernel_profile_id="<<x.first<<" dispatches="<<x.second.first<<" gpu_ms="<<x.second.second<<"\n";}
    bool supportsV22Ping()const{return supportsV22Gemm()&&prop.limits.maxComputeSharedMemorySize>=12672;}
    uint64_t maxStorageBytes()const{return prop.limits.maxStorageBufferRange;}
    uint64_t gpuSampleCount()const{return gpuSamples;}
    double gpuElapsedMs()const{return gpuWallMs;}
    std::string tuningIdentity()const{std::ostringstream s;s<<prop.vendorID<<':'<<prop.deviceID<<':'<<prop.driverVersion<<':'<<prop.apiVersion;for(auto b:prop.pipelineCacheUUID)s<<':'<<unsigned(b);return s.str();}
    double submissionWallMs()const{return syncWallMs;}
    size_t alloc(VkDeviceSize size,bool host=false,bool preferCached=false,bool requireCached=false){
        req(size>0&&size%4==0&&(host||size<=prop.limits.maxStorageBufferRange),"Invalid buffer size");
        bufs.emplace_back();auto& b=bufs.back();b.size=size;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};bi.size=size;bi.sharingMode=VK_SHARING_MODE_EXCLUSIVE;bi.usage=VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if(!host)bi.usage|=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        ck(vkCreateBuffer(dev,&bi,nullptr,&b.b),"buffer");
        VkMemoryDedicatedRequirements dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
        VkMemoryRequirements2 mr2{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};mr2.pNext=&dedicated;
        VkBufferMemoryRequirementsInfo2 ri{VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2};ri.buffer=b.b;
        vkGetBufferMemoryRequirements2(dev,&ri,&mr2);auto mr=mr2.memoryRequirements;
        VkMemoryPropertyFlags flags=host?(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT):VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        if(requireCached)flags|=VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        U type=mem.memoryTypeCount;
        for(U i=0;i<mem.memoryTypeCount;++i)if((mr.memoryTypeBits&(1u<<i))&&(mem.memoryTypes[i].propertyFlags&flags)==flags){
            if(type==mem.memoryTypeCount||(!host&&(mem.memoryTypes[type].propertyFlags&VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)&&!(mem.memoryTypes[i].propertyFlags&VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))||(host&&preferCached&&!(mem.memoryTypes[type].propertyFlags&VK_MEMORY_PROPERTY_HOST_CACHED_BIT)&&(mem.memoryTypes[i].propertyFlags&VK_MEMORY_PROPERTY_HOST_CACHED_BIT))||(host&&requireCached&&(mem.memoryTypes[type].propertyFlags&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)&&!(mem.memoryTypes[i].propertyFlags&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)))type=i;}
        req(type<mem.memoryTypeCount,"Required memory type unavailable");
        b.memoryType=type;
        VkDeviceSize offset=0;
        if(useArena&&!host&&!dedicated.requiresDedicatedAllocation&&!dedicated.prefersDedicatedAllocation){
            // Only device-local buffers, never images or mapped staging. Distinct aligned ranges.
            const VkDeviceSize blockBytes=8ull*1024*1024;
            if(mr.size<=blockBytes){
                ArenaBlock* chosen=nullptr;
                for(auto& block:arenas)if(block.type==type){
                    auto start=(block.used+mr.alignment-1)/mr.alignment*mr.alignment;
                    if(start<=block.size&&mr.size<=block.size-start){chosen=&block;offset=start;break;}
                }
                if(!chosen&&arenas.size()<128&&blockBytes<=allocationLimit-allocated&&blockBytes<=mem.memoryHeaps[mem.memoryTypes[type].heapIndex].size){
                    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};ai.allocationSize=blockBytes;ai.memoryTypeIndex=type;
                    VkDeviceMemory memory{};
                    if(vkAllocateMemory(dev,&ai,nullptr,&memory)==VK_SUCCESS){
                        arenas.push_back({memory,blockBytes,0,type});allocated+=blockBytes;chosen=&arenas.back();offset=0;
                    }
                }
                if(chosen){b.m=chosen->memory;b.pooled=true;chosen->used=offset+mr.size;}
            }
        }
        if(!b.pooled){
            VkMemoryDedicatedAllocateInfo dai{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};dai.buffer=b.b;
            VkMemoryAllocateInfo ma{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};ma.allocationSize=mr.size;ma.memoryTypeIndex=type;
            if(dedicated.requiresDedicatedAllocation||dedicated.prefersDedicatedAllocation)ma.pNext=&dai;
            if(mr.size>allocationLimit-allocated)throw std::runtime_error("Configured allocation budget exceeded: requested "+std::to_string(mr.size)+" bytes with "+std::to_string(allocated)+" of "+std::to_string(allocationLimit)+" committed (raise budget_mib or lower batch)");ck(vkAllocateMemory(dev,&ma,nullptr,&b.m),"memory");allocated+=mr.size;offset=0;
        }
        ck(vkBindBufferMemory(dev,b.b,b.m,offset),"bind");
        if(host)ck(vkMapMemory(dev,b.m,0,size,0,&b.map),"map staging");
        return bufs.size()-1;
    }
    size_t floats(size_t n){return alloc(VkDeviceSize(n)*4);}
    size_t tryCheckpointStage(VkDeviceSize bytes){
        if(bytes>allocationLimit-allocated)return 0;
        const auto oldCount=bufs.size();const auto oldAllocated=allocated;
        try{return alloc(bytes,true,true,true);}catch(const std::exception& ex){
            if(bufs.size()>oldCount){auto& b=bufs.back();if(b.map)vkUnmapMemory(dev,b.m);if(b.b)vkDestroyBuffer(dev,b.b,nullptr);if(b.m)vkFreeMemory(dev,b.m,nullptr);bufs.pop_back();allocated=oldAllocated;}
            std::cout<<"direct_checkpoint_fallback="<<ex.what()<<"\n";return 0;
        }
    }
    const void* downloadIntoStage(const std::vector<size_t>& ids,size_t dest){
        req(dest!=stage&&bufs.at(dest).map,"Invalid checkpoint staging buffer");VkDeviceSize offset=0;begin();barrier();
        for(size_t id:ids){auto& b=bufs.at(id);req(id!=dest&&offset<=bufs.at(dest).size&&b.size<=bufs.at(dest).size-offset,"Checkpoint staging capacity");VkBufferCopy region{0,offset,b.size};vkCmdCopyBuffer(cmd,b.b,bufs[dest].b,1,&region);offset+=b.size;}
        req(offset==bufs.at(dest).size,"Checkpoint staging size");barrier(VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_HOST_READ_BIT);submit();return bufs.at(dest).map;
    }
    // Binds one device-local control block at binding 4 of every descriptor set. Must be
    // called before any graph is recorded; cached descriptor sets are discarded.
    bool supportsControlBuffer()const{return layoutBindings==5;}
    void setControlBuffer(size_t id){
        req(layoutBindings==5&&graphs.empty()&&!bufs.at(id).map&&bufs.at(id).size>=32,"Control block binding unavailable or invalid");
        vkDeviceWaitIdle(dev);descriptors.clear();ck(vkResetDescriptorPool(dev,dp,0),"reset descriptors");controlBuffer=id;
    }
    // Process usage of device-local heaps as reported by the driver (VK_EXT_memory_budget);
    // -1 when the extension is not exposed. Not an estimate.
    int64_t deviceLocalUsage()const{
        if(!memoryBudget||!physical)return -1;
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};props.pNext=&budget;
        vkGetPhysicalDeviceMemoryProperties2(physical,&props);int64_t total=0;
        for(U i=0;i<props.memoryProperties.memoryHeapCount;++i)if(props.memoryProperties.memoryHeaps[i].flags&VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)total+=int64_t(budget.heapUsage[i]);
        return total;
    }
    uint64_t smallUploadCount()const{return smallUploads;}
    void begin(){ck(vkResetCommandBuffer(cmd,0),"reset command");
        if(!graphDescriptors&&(!persistentDescriptors||descriptors.size()>descriptorCapacity-256)){descriptors.clear();ck(vkResetDescriptorPool(dev,dp,0),"reset descriptors");}VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};ck(vkBeginCommandBuffer(cmd,&bi),"begin");if(profileGpu)startTime();if(profileKernels){kernelTrace.clear();vkCmdResetQueryPool(cmd,kernelQuery,0,2048);}}
    void barrier(VkPipelineStageFlags src=VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VkPipelineStageFlags dst=VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VkAccessFlags sa=VK_ACCESS_MEMORY_WRITE_BIT,VkAccessFlags da=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT){
        VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};b.srcAccessMask=sa;b.dstAccessMask=da;vkCmdPipelineBarrier(cmd,src,dst,0,1,&b,0,nullptr,0,nullptr);}
    void computeBarrier(){barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_SHADER_READ_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT);}
    void copy(size_t a,size_t b,VkDeviceSize bytes){req(a!=b&&bytes<=bufs.at(a).size&&bytes<=bufs.at(b).size,"Invalid copy");VkBufferCopy c{0,0,bytes};vkCmdCopyBuffer(cmd,bufs[a].b,bufs[b].b,1,&c);}
    void copyFrom(size_t a,size_t b,VkDeviceSize bytes,VkDeviceSize offset){req(a!=b&&offset<=bufs.at(a).size&&bytes<=bufs.at(a).size-offset&&bytes<=bufs.at(b).size,"Invalid source offset copy");VkBufferCopy c{offset,0,bytes};vkCmdCopyBuffer(cmd,bufs[a].b,bufs[b].b,1,&c);}
    bool supportsV22Gemm()const{return prop.limits.maxComputeWorkGroupInvocations>=128&&prop.limits.maxComputeWorkGroupSize[0]>=16&&prop.limits.maxComputeWorkGroupSize[1]>=8&&prop.limits.maxComputeSharedMemorySize>=8512;}
    void copyAt(size_t a,size_t b,VkDeviceSize bytes,VkDeviceSize offset){req(a!=b&&bytes<=bufs.at(a).size&&offset<=bufs.at(b).size&&bytes<=bufs.at(b).size-offset,"Invalid offset copy");VkBufferCopy c{0,offset,bytes};vkCmdCopyBuffer(cmd,bufs[a].b,bufs[b].b,1,&c);}
    void poison(size_t i){vkCmdFillBuffer(cmd,bufs.at(i).b,0,VK_WHOLE_SIZE,0x7fc00000u);}
    void startTime(){if(query){vkCmdResetQueryPool(cmd,query,0,2);vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,query,0);}}
    void endTime(){if(query)vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,query,1);}
    std::array<double,2> submit(bool timed=false){
        if(profileGpu)endTime();ck(vkEndCommandBuffer(cmd),"end");auto result=replay(timed||profileGpu);
        if(profileGpu&&result[1]>=0){++gpuSamples;gpuWallMs+=result[1];}
        if(profileKernels&&!kernelTrace.empty()){std::vector<uint64_t> ts(kernelTrace.size()*2);ck(vkGetQueryPoolResults(dev,kernelQuery,0,U(ts.size()),ts.size()*8,ts.data(),8,VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT),"kernel query result");for(size_t i=0;i<kernelTrace.size();++i){uint64_t d=ts[2*i+1]-ts[2*i];if(bits<64)d&=(uint64_t(1)<<bits)-1;auto& s=kernelTotals[kernelTrace[i]];++s.first;s.second+=double(d)*prop.limits.timestampPeriod/1e6;}}
        return result;
    }
    uint64_t graphRecordCount()const{return graphRecords;}
    uint64_t graphReplayCount()const{return graphReplays;}
    void runGraph(uint64_t key,const std::function<void()>& record){
        // Not both profilers at once: kernel timestamps are collected on the recorded pass only.
        req(graphDescriptors&&reuseDescriptors&&!(profileGpu&&profileKernels),"Graph mode requires pinned descriptors and not both profilers");
        VkCommandBuffer normal=cmd;auto it=graphs.find(key);
        try{
            if(it==graphs.end()){
                req(graphs.size()<8,"Graph cache capacity");VkCommandBuffer g{};
                VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};ai.commandPool=pool;ai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ai.commandBufferCount=1;ck(vkAllocateCommandBuffers(dev,&ai,&g),"graph allocate");
                cmd=g;VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};ck(vkBeginCommandBuffer(cmd,&bi),"graph begin");barrier();record();barrier();ck(vkEndCommandBuffer(cmd),"graph end");graphs.emplace(key,g);++graphRecords;
            }else{cmd=it->second;++graphReplays;}
            replay();cmd=normal;
        }catch(...){cmd=normal;throw;}
    }
    // Caller must not reset command pool/descriptors or destroy buffers between replays.
    std::array<double,2> replay(bool timed=false){
        ck(vkResetFences(dev,1,&fence),"reset fence");
        VkSubmitInfo s{VK_STRUCTURE_TYPE_SUBMIT_INFO};s.commandBufferCount=1;s.pCommandBuffers=&cmd;
        auto start=std::chrono::steady_clock::now();ck(vkQueueSubmit(queue,1,&s,fence),"submit");ck(vkWaitForFences(dev,1,&fence,VK_TRUE,UINT64_MAX),"wait");
        double wall=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count(),gpu=-1;
        ++syncSubmissions;syncWallMs+=wall;
        if(timed&&query){uint64_t ts[2]{};ck(vkGetQueryPoolResults(dev,query,0,2,sizeof(ts),ts,8,VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT),"query result");
            uint64_t d=ts[1]-ts[0];if(bits<64)d&=(uint64_t(1)<<bits)-1;gpu=double(d)*prop.limits.timestampPeriod/1e6;}
        return {wall,gpu};
    }
    // Host-nonblocking uploads on the existing queue; explicit bounded staging ring.
    // Queue ordering and transfer barriers protect later compute. No dedicated DMA
    // overlap claim; one host thread owns the Engine and queue.
    void waitUploads(){
        for(auto& slot:asyncSlots)if(slot.pending){ck(vkWaitForFences(dev,1,&slot.fence,VK_TRUE,UINT64_MAX),"async upload wait");slot.pending=false;}
    }
    void uploadAsync(size_t id,const Vec& data){uploadAsyncGroup({{id,&data}},false);}
    void uploadSmallAsync(const std::vector<std::pair<size_t,const Vec*>>& items){uploadAsyncGroup(items,true);++smallUploads;}
    void uploadAsyncGroup(const std::vector<std::pair<size_t,const Vec*>>& items,bool small){
        VkDeviceSize bytes=0;req(!items.empty(),"Empty async upload");
        for(const auto& item:items){auto n=item.second->size()*4;req(n&&n==bufs.at(item.first).size&&n<=bufs.at(stage).size-bytes&&!bufs.at(item.first).map,"Async upload mismatch");bytes+=n;}
        // 64 KiB: the per-step control upload scales with R=B*T; 16 KiB capped batches at 24.
        if(small)req(bytes<=65536,"Small upload capacity");
        auto& slot=asyncSlots[asyncIndex++%asyncSlots.size()];
        if(slot.pending){ck(vkWaitForFences(dev,1,&slot.fence,VK_TRUE,UINT64_MAX),"async slot wait");slot.pending=false;}
        if(!slot.command){
            slot.staging=alloc(small?65536:bufs.at(stage).size,true); // matches the raised small-upload cap
            VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            ca.commandPool=pool;ca.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ca.commandBufferCount=1;
            ck(vkAllocateCommandBuffers(dev,&ca,&slot.command),"async command");
            VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};ck(vkCreateFence(dev,&fi,nullptr,&slot.fence),"async fence");
        }
        req(bytes<=bufs.at(slot.staging).size,"Async slot capacity");VkDeviceSize offset=0;
        for(const auto& item:items){auto n=item.second->size()*4;std::memcpy(static_cast<char*>(bufs.at(slot.staging).map)+offset,item.second->data(),n);offset+=n;}
        ck(vkResetCommandBuffer(slot.command,0),"async reset");
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};bi.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        ck(vkBeginCommandBuffer(slot.command,&bi),"async begin");
        VkMemoryBarrier pre{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        pre.srcAccessMask=VK_ACCESS_HOST_WRITE_BIT|VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
        pre.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(slot.command,VK_PIPELINE_STAGE_HOST_BIT|VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&pre,0,nullptr,0,nullptr);
        offset=0;for(const auto& item:items){auto n=item.second->size()*4;VkBufferCopy region{offset,0,n};vkCmdCopyBuffer(slot.command,bufs.at(slot.staging).b,bufs.at(item.first).b,1,&region);offset+=n;}
        VkMemoryBarrier post{VK_STRUCTURE_TYPE_MEMORY_BARRIER};post.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
        post.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(slot.command,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,0,1,&post,0,nullptr,0,nullptr);
        ck(vkEndCommandBuffer(slot.command),"async end");
        ck(vkResetFences(dev,1,&slot.fence),"async fence reset");
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};si.commandBufferCount=1;si.pCommandBuffers=&slot.command;
        ck(vkQueueSubmit(queue,1,&si,slot.fence),"async submit");slot.pending=true;
    }
    void upload(size_t id,const Vec& data){
        VkDeviceSize bytes=data.size()*4;req(bytes<=bufs[stage].size&&bytes==bufs.at(id).size,"Upload mismatch");
        std::memcpy(bufs[stage].map,data.data(),size_t(bytes));begin();
        barrier(VK_PIPELINE_STAGE_HOST_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_HOST_WRITE_BIT,VK_ACCESS_TRANSFER_READ_BIT);
        copy(stage,id,bytes);barrier();submit();}
    void uploadPair(size_t a,const Vec& av,size_t b,const Vec& bv){
        const VkDeviceSize na=av.size()*4,nb=bv.size()*4;
        req(a!=b&&na&&nb&&na==bufs.at(a).size&&nb==bufs.at(b).size&&na+nb<=bufs.at(stage).size,"Upload pair mismatch");
        auto ptr=static_cast<char*>(bufs[stage].map);
        std::memcpy(ptr,av.data(),size_t(na));std::memcpy(ptr+na,bv.data(),size_t(nb));
        begin();barrier(VK_PIPELINE_STAGE_HOST_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_HOST_WRITE_BIT,VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferCopy ca{0,0,na},cb{na,0,nb};vkCmdCopyBuffer(cmd,bufs[stage].b,bufs[a].b,1,&ca);vkCmdCopyBuffer(cmd,bufs[stage].b,bufs[b].b,1,&cb);barrier();submit();
    }
    void downloadSequenceBytes(const std::vector<size_t>& ids,const std::function<void(const void*,size_t)>& consume){
        size_t first=0;while(first<ids.size()){
            size_t end=first;VkDeviceSize total=0,capacity=bufs.at(stage).size;
            while(end<ids.size()&&bufs.at(ids[end]).size<=capacity-total){total+=bufs.at(ids[end]).size;++end;}
            req(end>first,"Checkpoint tensor exceeds readback capacity");
            begin();barrier();VkDeviceSize offset=0;
            for(size_t i=first;i<end;++i){auto& b=bufs.at(ids[i]);VkBufferCopy region{0,offset,b.size};vkCmdCopyBuffer(cmd,b.b,bufs[stage].b,1,&region);offset+=b.size;}
            barrier(VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_HOST_READ_BIT);submit();
            offset=0;for(size_t i=first;i<end;++i){auto bytes=bufs.at(ids[i]).size;consume(static_cast<const char*>(bufs[stage].map)+offset,size_t(bytes));offset+=bytes;}
            first=end;
        }
    }
    void downloadSequence(const std::vector<size_t>& ids,const std::function<void(const float*,size_t)>& consume){
        downloadSequenceBytes(ids,[&](const void* bytes,size_t n){Vec v(n/4);std::memcpy(v.data(),bytes,n);consume(v.data(),v.size());});
    }
    Vec download(size_t id){
        auto bytes=bufs.at(id).size;req(bytes<=bufs[stage].size,"Readback too large");begin();barrier();copy(id,stage,bytes);
        barrier(VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_HOST_READ_BIT);submit();
        Vec out(size_t(bytes/4));std::memcpy(out.data(),bufs[stage].map,size_t(bytes));return out;}
    void dispatch(U kernel,std::array<size_t,4> ids,P p,U x,U y=1,const P* extra=nullptr){
        req(kernel<pipes.size()&&pipes[kernel]&&x&&y&&x<=prop.limits.maxComputeWorkGroupCount[0]&&y<=prop.limits.maxComputeWorkGroupCount[1],"Dispatch limit");
        req(ids[2]!=ids[0]&&ids[2]!=ids[1]&&ids[2]!=ids[3],"Output alias");
        VkDescriptorSet ds{};
        auto cached=descriptors.find(ids);
        if(reuseDescriptors&&cached!=descriptors.end()){ds=cached->second;++descriptorHits;}
        else{
        req(!graphDescriptors||descriptors.size()<descriptorCapacity,"Pinned graph descriptor capacity exceeded");
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};ai.descriptorPool=dp;ai.descriptorSetCount=1;ai.pSetLayouts=&dsl;
        ck(vkAllocateDescriptorSets(dev,&ai,&ds),"descriptor set");++descriptorAllocations;
        std::array<VkDescriptorBufferInfo,5> infos{};std::array<VkWriteDescriptorSet,5> writes{};U bound=controlBuffer==SIZE_MAX?4u:5u;
        for(U i=0;i<bound;++i){auto& b=bufs.at(i<4?ids[i]:controlBuffer);infos[i]={b.b,0,b.size};writes[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;writes[i].dstSet=ds;writes[i].dstBinding=i;writes[i].descriptorCount=1;writes[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;writes[i].pBufferInfo=&infos[i];}
        vkUpdateDescriptorSets(dev,bound,writes.data(),0,nullptr);if(reuseDescriptors)descriptors.emplace(ids,ds);}
        vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipes[kernel]);vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&ds,0,nullptr);vkCmdPushConstants(cmd,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,16,&p);P zero{};vkCmdPushConstants(cmd,pl,VK_SHADER_STAGE_COMPUTE_BIT,16,16,extra?extra:&zero);if(profileKernels){req(kernelTrace.size()<1024,"Kernel timestamp capacity");U idx=U(kernelTrace.size()*2);barrier();vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,kernelQuery,idx);vkCmdDispatch(cmd,x,y,1);barrier();vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,kernelQuery,idx+1);kernelTrace.push_back(kernel);}else vkCmdDispatch(cmd,x,y,1);
    }
    void gemm(size_t a,size_t b,size_t c,size_t bias,U m,U n,U k,U flags,bool native=false,U variant=0){
        req(!native||(nativeHalf&&(flags&1)),"Native FP16 unavailable");
        auto size=[&](size_t id){return bufs.at(id).size;};auto need=[&](uint64_t count){return (flags&1)?((count+1)/2)*4:count*4;};
        req(m&&n&&k&&flags<=7&&size(a)>=need(uint64_t(m)*k)&&size(b)>=need(uint64_t(k)*n)&&size(c)>=uint64_t(m)*n*4&&(!(flags&2)||size(bias)>=uint64_t(n)*4),"GEMM shape");
        req(variant<=6,"Invalid GEMM variant");
        req(variant!=6||(!(flags&1)&&!native&&n%4==0&&k%4==0),"Vector GEMM requires aligned FP32 row strides");
        U tileM=variant==3?64u:variant>=2?32u:16u,tileN=variant?32u:16u;
        U kernel=variant==6?17u:variant==5?(native?16u:15u):variant==4?(native?14u:13u):variant==3?(native?10u:9u):variant?(native?6u+variant:4u+variant):(native?3u:0u);
        dispatch(kernel,{a,b,c,bias},{m,n,k,flags},(n+tileN-1)/tileN,(m+tileM-1)/tileM);}
    bool hasVariant(U variant,bool native=false) const {return variant<=6 && !(variant==6&&native) && pipes[variant==6?17u:variant==5?(native?16u:15u):variant==4?(native?14u:13u):variant==3?(native?10u:9u):variant?(native?6u+variant:4u+variant):(native?3u:0u)]!=VK_NULL_HANDLE;}
    void streamCopy(size_t a,size_t c,bool vectorized,U groups){
        auto bytes=bufs.at(a).size;U width=vectorized?16u:4u;
        req(bytes==bufs.at(c).size&&bytes%width==0&&bytes/width<=UINT32_MAX,"Invalid stream buffer size");
        dispatch(vectorized?12u:11u,{a,a,c,a},{U(bytes/width),0,0,0},groups);
    }
    U streamGroups(VkDeviceSize bytes,bool vectorized,U requested) const {
        uint64_t items=bytes/(vectorized?16u:4u);
        return U(std::min<uint64_t>({(items+127)/128,requested,prop.limits.maxComputeWorkGroupCount[0]}));
    }
    void bufferReport(size_t id,const char* name) const {
        auto& b=bufs.at(id);auto& t=mem.memoryTypes[b.memoryType];
        std::cout<<"buffer="<<name<<" bytes="<<b.size<<" memory_type="<<b.memoryType<<" heap="<<t.heapIndex
                 <<" flags="<<t.propertyFlags<<" device_local="<<bool(t.propertyFlags&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                 <<" host_visible="<<bool(t.propertyFlags&VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)<<"\n";
    }
    void pack(size_t a,size_t c,U n){req(n&&bufs.at(a).size>=uint64_t(n)*4&&bufs.at(c).size>=uint64_t((n+1)/2)*4,"Pack shape");dispatch(1,{a,a,c,a},{n,0,0,0},(n+255)/256);}
    void neural(size_t a,size_t b,size_t c,U m,U n,U mode){
        auto bytes=uint64_t(m)*n*4;req(m&&n&&mode<=3&&bufs.at(a).size>=bytes&&bufs.at(c).size>=bytes&&(mode!=3||bufs.at(b).size>=bytes),"Neural shape");
        dispatch(2,{a,b,c,a},{m,n,0,mode},m);}
    void training(size_t a,size_t b,size_t c,size_t d,U m,U n,U k,U mode){
        auto sz=[&](size_t id){return bufs.at(id).size/4;};
        req(m&&mode<=5,"Training shape");
        uint64_t count=m;
        if(mode==0){count=uint64_t(m)*n;req(n&&sz(a)>=count&&sz(c)>=count,"Transpose shape");}
        else if(mode==3){count=n;req(n&&sz(a)>=uint64_t(m)*n&&sz(c)>=n,"Bias grad shape");}
        else{
            req(sz(a)>=m&&sz(b)>=m&&sz(c)>=m,"Training element count");
            if(mode>=4){float lr;std::memcpy(&lr,&n,4);req(std::isfinite(lr)&&lr>0&&lr<=1,"Invalid learning rate");}
            if(mode==5)req(k&&sz(d)>=uint64_t(m)*2&&d!=a&&d!=b&&d!=c,"AdamW state");
        }
        req(count<=UINT32_MAX-127,"Training dispatch size");
        dispatch(4,{a,b,c,d},{m,n,k,mode},U((count+127)/128));
    }
    void zero(size_t id){vkCmdFillBuffer(cmd,bufs.at(id).b,0,VK_WHOLE_SIZE,0);}
    bool hasNativeHalf()const{return nativeHalf;}
    // Phoenix dispatcher accessors. setPhoenixArch must precede init().
    void setPhoenixArch(const std::string& request){phoenixRequest=request.empty()?"auto":request;}
    const phoenix::Profile& phoenixArch()const{return phoenixProfile;}
    const phoenix::Profile& phoenixDetectedArch()const{return phoenixDetected;}
    const phoenix::Caps& phoenixCapabilities()const{return phoenixCaps;}
    std::string driverIdentity()const{std::ostringstream s;s<<driverId<<'|'<<driverName<<'|'<<driverInfo<<'|'<<prop.driverVersion;return s.str();}
    bool isNavi21XT()const{
        return prop.vendorID==0x1002 && std::string(prop.deviceName).find("RX 6950 XT")!=std::string::npos;
    }
    bool isRDNA4Target()const{return prop.vendorID==0x1002&&std::string(prop.deviceName).find("9070 XT")!=std::string::npos;}
    uint64_t localHeapBytes()const{uint64_t total=0;for(U i=0;i<mem.memoryHeapCount;++i)if(mem.memoryHeaps[i].flags&VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)total+=mem.memoryHeaps[i].size;return total;}
    void memoryReport(){size_t pooled=0;for(auto& b:bufs)if(b.pooled)++pooled;
        std::cout<<"allocated_bytes_including_staging="<<allocated<<" buffers="<<bufs.size()
                 <<" allocations="<<bufs.size()-pooled+arenas.size()<<" pooled_buffers="<<pooled<<" arena_blocks="<<arenas.size()<<"\n";}
};
// Apex Matrix V1 startup probe: measures cooperative-matrix FP16 GEMM against the V3.1
// FP16 kernels on the given shapes with separate, short-lived engines. Returns the wave size
// to use (32/64), or 0 when unsupported, incorrect or not faster. Never throws.
struct MatrixProbe{U wave=0;std::string reason;double matrixMs=0,halfMs=0;};
static MatrixProbe probeCooperativeMatrix(const std::filesystem::path& dir,U device,const std::vector<std::array<U,4>>& shapes);
static Vec randomVec(size_t n,std::mt19937& rng){Vec x(n);std::uniform_real_distribution<float>d(-1,1);for(auto& v:x)v=d(rng);return x;}
static Vec cpuGemm(const Vec& a,const Vec& b,const Vec& bias,U m,U n,U k,U flags){
    Vec c(size_t(m)*n);for(U i=0;i<m;++i)for(U j=0;j<n;++j){double s=0;for(U t=0;t<k;++t)s+=double(a[size_t(i)*k+t])*b[size_t(t)*n+j];if(flags&2)s+=bias[j];if(flags&4)s=std::max(s,0.);c[size_t(i)*n+j]=float(s);}return c;}
static Vec cpuNeural(const Vec& a,const Vec& b,U m,U n,U mode){
    Vec c(a.size());for(U i=0;i<m;++i){size_t off=size_t(i)*n;double mean=0,var=0,mx=-std::numeric_limits<double>::infinity(),sum=0;
        for(U j=0;j<n;++j){mean+=a[off+j];mx=std::max(mx,double(a[off+j]));}mean/=n;
        for(U j=0;j<n;++j){double x=a[off+j];var+=(x-mean)*(x-mean);sum+=std::exp(x-mx);}var/=n;
        for(U j=0;j<n;++j){double x=a[off+j];c[off+j]=float(mode==0?std::exp(x-mx)/sum:mode==1?(x-mean)/std::sqrt(var+1e-5):mode==2?.5*x*(1+std::tanh(.7978845608*(x+.044715*x*x*x))):x+b[off+j]);}}
    return c;}
static void compare(const Vec& got,const Vec& ref,double atol,double rtol,const char* name){
    req(got.size()==ref.size(),"Output shape");double max=0;size_t failures=0;for(size_t i=0;i<got.size();++i){double err=std::abs(double(got[i])-ref[i]);if(!std::isfinite(got[i])||err>atol+rtol*std::abs(ref[i]))++failures;else max=std::max(max,err);}
    std::cout<<name<<" max_passing_abs_error="<<max<<" failures="<<failures<<"\n";req(!failures,"Numerical validation failed");}
static U parse(const char* s,U max){size_t end=0;auto n=std::stoul(s,&end);req(end==std::strlen(s)&&n<=max,"Invalid numeric argument");return U(n);}
static double median(std::vector<double> x){std::sort(x.begin(),x.end());return (x[(x.size()-1)/2]+x[x.size()/2])/2;}
static MatrixProbe probeCooperativeMatrix(const std::filesystem::path& dir,U device,const std::vector<std::array<U,4>>& shapes){
    MatrixProbe out;
    auto timeRun=[](Engine& e,const std::function<void()>& run){std::vector<double> t;for(int rep=0;rep<4;++rep){e.begin();e.startTime();run();e.endTime();e.barrier();auto r=e.submit(true);if(rep)t.push_back(r[1]>0?r[1]:r[0]);}return median(t);};
    try{
        std::vector<std::array<U,4>> usable;for(auto s:shapes)if(s[0]%32==0&&s[1]%32==0&&s[2]%16==0&&Engine::v3Aligned(s[0],s[1],s[2],s[3]&3))usable.push_back(s);
        if(usable.empty()){out.reason="no shape is a multiple of 32x32x16";return out;}
        std::mt19937 rng(5);
        {Engine e;e.init(device,dir,64u*1024*1024,false);e.setDescriptorReuse(true);
         if(!e.loadV31Half(dir)){out.reason="no V3.1 FP16 baseline (shaderFloat16 unavailable)";return out;}
         for(auto s:usable){U m=s[0],n=s[1],k=s[2],f=s[3]&3;auto a=e.floats(size_t(m)*k),b=e.floats(size_t(k)*n),c=e.floats(size_t(m)*n),pa=e.floats((size_t(m)*k+1)/2),pb=e.floats((size_t(k)*n+1)/2);
             e.upload(a,randomVec(size_t(m)*k,rng));e.upload(b,randomVec(size_t(k)*n,rng));e.begin();e.pack(a,pa,m*k);e.pack(b,pb,k*n);e.barrier();e.submit();
             double best=1e30;for(U cfg=0;cfg<Engine::kHalfConfigs;++cfg)best=std::min(best,timeRun(e,[&]{e.v31HalfGemm(pa,pb,c,a,m,n,k,f,cfg);}));out.halfMs+=best;}}
        double bestMatrix=1e30;U bestWave=0;std::string last;
        for(U wave:{32u,64u}){
            try{Engine e;e.init(device,dir,64u*1024*1024,false,wave,true,0,16);e.setDescriptorReuse(true);e.loadExtra(dir,136,"apex_v2_half.spv");
                req(e.loadVariant(dir/("apex_v31_matrix_w"+std::to_string(wave)+".spv"),170,wave),"matrix pipeline rejected");
                double total=0;
                for(auto s:usable){U m=s[0],n=s[1],k=s[2],f=s[3]&3;auto a=e.floats(size_t(m)*k),b=e.floats(size_t(k)*n),c=e.floats(size_t(m)*n),pa=e.floats((size_t(m)*k+1)/2),pb=e.floats((size_t(k)*n+1)/2);
                    e.upload(a,randomVec(size_t(m)*k,rng));e.upload(b,randomVec(size_t(k)*n,rng));
                    e.begin();e.pack(a,pa,m*k);e.pack(b,pb,k*n);e.barrier();e.dispatch(136,{pa,pb,c,a},{m,n,k,f},(n+31)/32,(m+31)/32);e.barrier();e.submit();auto ref=e.download(c);
                    double rms=0;for(float x:ref)rms+=double(x)*x;rms=std::sqrt(rms/ref.size());
                    e.begin();e.poison(c);e.barrier();e.dispatch(170,{pa,pb,c,a},{m,n,k,f},n/32,m/32);e.barrier();e.submit();auto got=e.download(c);
                    for(size_t i=0;i<got.size();++i)req(std::isfinite(got[i])&&std::abs(double(got[i])-ref[i])<=1e-3+1e-3*rms,"matrix result incorrect");
                    total+=timeRun(e,[&]{e.dispatch(170,{pa,pb,c,a},{m,n,k,f},n/32,m/32);});
                }
                if(total<bestMatrix){bestMatrix=total;bestWave=wave;}
            }catch(const std::exception& ex){last="wave"+std::to_string(wave)+": "+ex.what();}
        }
        if(!bestWave){out.reason=last.empty()?"unsupported":last;return out;}
        out.matrixMs=bestMatrix;
        if(bestMatrix<out.halfMs*0.97)out.wave=bestWave;else out.reason="slower than V3.1 FP16 ("+std::to_string(bestMatrix)+" ms vs "+std::to_string(out.halfMs)+" ms)";
    }catch(const std::exception& ex){out.reason=ex.what();}
    return out;
}
#ifndef BIOCOMPUTE_NO_MAIN
int main(int argc,char** argv){try{
    req(argc==7,"Usage: biocompute_engine gemm|packed|native|neural|copy M N K shader_dir device_index");
    std::string mode=argv[1];req(mode=="gemm"||mode=="packed"||mode=="native"||mode=="neural"||mode=="copy","Unknown mode");
    U m=parse(argv[2],1024),n=parse(argv[3],1024),k=parse(argv[4],1024);req(m&&n&&k,"Positive dimensions required");
    U device=parse(argv[6],1024);
    size_t ac=size_t(m)*k,bc=size_t(k)*n,cc=size_t(m)*n;
    Engine e;e.init(device,argv[5],4*std::max({ac,bc,cc,size_t(n)}));
    if(mode=="native"&&!e.hasNativeHalf()){std::cout<<"SKIP: native FP16 feature not exposed\n";return 77;}
    std::mt19937 rng(42);Vec av=randomVec(ac,rng),bv=randomVec(bc,rng),bias=randomVec(n,rng);
    if(mode=="copy"){
        auto src=e.floats(cc),dst=e.floats(cc);Vec data=randomVec(cc,rng);e.upload(src,data);
        std::vector<double> times,host;
        for(int rep=0;rep<12;++rep){
            e.begin();e.poison(dst);e.barrier();e.startTime();
            e.copy(src,dst,cc*4);e.endTime();e.barrier();auto t=e.submit(true);
            compare(e.download(dst),data,0,0,"device copy");
            if(rep>=2){host.push_back(t[0]);if(t[1]>=0)times.push_back(t[1]);}
        }
        std::cout<<"copy_bytes="<<cc*4<<" median_submit_ms="<<median(host)<<"\n";
        if(!times.empty()&&median(times)>0)std::cout<<"median_gpu_ms="<<median(times)<<" effective_read_write_GBps="<<2.*cc*4/(median(times)*1e6)<<"\n";
        e.memoryReport();std::cout<<"PASS\n";return 0;
    }
    auto a=e.floats(ac),b=e.floats(bc),c=e.floats(cc),d=e.floats(n);
    e.upload(a,av);e.upload(b,bv);e.upload(d,bias);
    if(mode=="packed"||mode=="native"){
        // FP16 storage with FP32 arithmetic. Inputs quantized to exactly representable
        // binary16 values for a strict CPU reference independent of GPU packing.
        auto pa=e.floats((ac+1)/2),pb=e.floats((bc+1)/2);
        for(auto& v:av)v=std::round(v*(mode=="native"?16:1024))/(mode=="native"?16:1024);
        for(auto& v:bv)v=std::round(v*(mode=="native"?16:1024))/(mode=="native"?16:1024);
        e.upload(a,av);e.upload(b,bv);e.begin();e.pack(a,pa,U(ac));e.pack(b,pb,U(bc));e.barrier();e.submit();
        // Compare packed words against independent exact binary16 encoding.
        auto checkPack=[&](size_t id,const Vec& src){
            Vec raw=e.download(id);
            auto half=[](float x)->U{
                if(x==0)return std::signbit(x)?0x8000u:0u;
                int exponent=0;float frac=std::frexp(std::abs(x),&exponent);
                return (std::signbit(x)?0x8000u:0u)|U((exponent+14)<<10)|U((frac*2-1)*1024);
            };
            for(size_t i=0;i<raw.size();++i){
                U word=0;std::memcpy(&word,&raw[i],4);
                U expected=half(src[i*2])|(i*2+1<src.size()?half(src[i*2+1])<<16:0u);
                req(word==expected,"Packed binary16 mismatch");
            }
        };
        checkPack(pa,av);checkPack(pb,bv);
        a=pa;b=pb;
    }
    U flags=(mode=="packed"||mode=="native")?1:0;
    auto ref=cpuGemm(av,bv,bias,m,n,k,flags);
    // Native mode rounds each multiplication to binary16 before FP32 accumulation.
    // For the initial correctness test use binary16 products exactly representable:
    // regenerate inputs from multiples of 1/16, whose products are exact.
    // (Packed mode retains finer 1/1024 input grid.)
    std::vector<double> wall,gpu;
    for(int i=0;i<12;++i){e.begin();e.poison(c);e.barrier();e.startTime();e.gemm(a,b,c,d,m,n,k,flags,mode=="native");e.endTime();e.barrier();auto t=e.submit(true);auto out=e.download(c);
        compare(out,ref,.002,.0002,"gemm");if(i>=2){wall.push_back(t[0]);if(t[1]>=0)gpu.push_back(t[1]);}}
    std::cout<<"M="<<m<<" N="<<n<<" K="<<k<<" mode="<<mode<<" median_submit_ms="<<median(wall)<<"\n";
    if(!gpu.empty()){double ms=median(gpu);std::cout<<"median_gpu_ms="<<ms;if(ms>0)std::cout<<" kernel_GFLOPS="<<2.*m*n*k/(ms*1e6);std::cout<<"\n";}
    if(mode=="neural"){
        auto t=e.floats(cc),u=e.floats(cc),v=e.floats(cc),w=e.floats(cc);Vec residual=randomVec(cc,rng);e.upload(w,residual);
        auto linear=cpuGemm(av,bv,bias,m,n,k,2),relu=cpuGemm(av,bv,bias,m,n,k,6);
        e.begin();e.poison(c);e.barrier();e.gemm(a,b,c,d,m,n,k,6);e.barrier();e.submit();compare(e.download(c),relu,.002,.0002,"fused bias relu");
        e.begin();e.poison(c);e.poison(t);e.poison(u);e.poison(v);e.barrier();
        e.gemm(a,b,c,d,m,n,k,2);e.barrier();e.neural(c,c,t,m,n,2);e.barrier();e.neural(t,w,u,m,n,3);e.barrier();e.neural(u,u,v,m,n,1);e.barrier();e.neural(v,v,t,m,n,0);e.barrier();e.submit();
        auto gelu=cpuNeural(linear,linear,m,n,2);auto added=cpuNeural(gelu,residual,m,n,3);auto norm=cpuNeural(added,added,m,n,1);auto soft=cpuNeural(norm,norm,m,n,0);
        compare(e.download(c),linear,.002,.0002,"linear");compare(e.download(u),added,.003,.0003,"gelu residual");compare(e.download(v),norm,.003,.0003,"layernorm");compare(e.download(t),soft,.0005,.001,"softmax");
        Vec extreme(cc);for(size_t i=0;i<cc;++i)extreme[i]=1000.f+float(i%n)*.25f;
        e.upload(c,extreme);e.begin();e.poison(t);e.barrier();e.neural(c,c,t,m,n,0);e.barrier();e.submit();compare(e.download(t),cpuNeural(extreme,extreme,m,n,0),.00005,.0002,"extreme softmax");
    }
    e.memoryReport();std::cout<<"PASS\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}

#endif
