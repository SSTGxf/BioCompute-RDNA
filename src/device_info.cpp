#include <vulkan/vulkan.h>
#include <iostream>
#include <vector>
#include <cstring>
#include <cstdint>
#include <algorithm>
#include <iomanip>
#include <sstream>
#include <string>
#include "phoenix_arch.hpp"
int main(){
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};ai.pApplicationName="BioCompute 0.9.5.1";ai.apiVersion=VK_API_VERSION_1_1;
    uint32_t loader=VK_API_VERSION_1_0;auto enumerate=reinterpret_cast<PFN_vkEnumerateInstanceVersion>(vkGetInstanceProcAddr(nullptr,"vkEnumerateInstanceVersion"));
    if(enumerate&&enumerate(&loader)==VK_SUCCESS&&loader>=VK_API_VERSION_1_1)ai.apiVersion=std::min(loader,uint32_t(VK_API_VERSION_1_3));
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};ci.pApplicationInfo=&ai;VkInstance inst{};
    if(vkCreateInstance(&ci,nullptr,&inst)!=VK_SUCCESS){std::cerr<<"Vulkan instance failed\n";return 1;}
    uint32_t count=0;auto status=vkEnumeratePhysicalDevices(inst,&count,nullptr);
    if(status!=VK_SUCCESS||!count){vkDestroyInstance(inst,nullptr);std::cerr<<"No Vulkan adapter\n";return 1;}
    std::vector<VkPhysicalDevice> devs(count);
    if(vkEnumeratePhysicalDevices(inst,&count,devs.data())!=VK_SUCCESS){vkDestroyInstance(inst,nullptr);return 1;}
    for(uint32_t i=0;i<count;++i){
        VkPhysicalDeviceProperties p{};vkGetPhysicalDeviceProperties(devs[i],&p);
        uint32_t extCount=0;vkEnumerateDeviceExtensionProperties(devs[i],nullptr,&extCount,nullptr);
        std::vector<VkExtensionProperties> extensions(extCount);
        vkEnumerateDeviceExtensionProperties(devs[i],nullptr,&extCount,extensions.data());
        bool budget=false,halfExt=false;
        auto has=[&](const char* name){return std::any_of(extensions.begin(),extensions.end(),[&](const auto& x){return std::strcmp(x.extensionName,name)==0;});};
        uint32_t api=std::min(ai.apiVersion,p.apiVersion);
        for(const auto& x:extensions){if(!std::strcmp(x.extensionName,VK_EXT_MEMORY_BUDGET_EXTENSION_NAME))budget=true;if(!std::strcmp(x.extensionName,VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME))halfExt=true;}
        VkPhysicalDeviceMemoryBudgetPropertiesEXT b{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 m{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};if(budget)m.pNext=&b;
        vkGetPhysicalDeviceMemoryProperties2(devs[i],&m);
        VkPhysicalDeviceShaderFloat16Int8Features f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
        VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        if(halfExt||api>=VK_API_VERSION_1_2)features.pNext=&f;
        vkGetPhysicalDeviceFeatures2(devs[i],&features);
        std::cout<<"adapter_index="<<i<<" device="<<p.deviceName<<" vendor="<<p.vendorID<<" device_id="<<p.deviceID<<" driver="<<p.driverVersion<<" api_version="<<p.apiVersion<<" native_fp16_available="<<f.shaderFloat16<<" memory_budget_available="<<budget<<"\n";
        VkPhysicalDeviceIDProperties ids{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceSubgroupProperties sg{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        VkPhysicalDeviceProperties2 pp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};pp.pNext=&ids;ids.pNext=&sg;vkGetPhysicalDeviceProperties2(devs[i],&pp);
        auto uuid=[](const uint8_t* bytes){std::ostringstream o;o<<std::hex<<std::setfill('0');for(uint32_t j=0;j<VK_UUID_SIZE;++j)o<<std::setw(2)<<unsigned(bytes[j]);return o.str();};
        const bool rdna4=p.vendorID==0x1002&&std::string(p.deviceName).find("9070 XT")!=std::string::npos;
        std::cout<<"adapter_index="<<i<<" gpu_profile="<<(rdna4?"rdna4_rx9070xt":"generic")<<" device_uuid="<<uuid(ids.deviceUUID)<<" driver_uuid="<<uuid(ids.driverUUID)<<" negotiated_api="<<api<<" subgroup_size="<<sg.subgroupSize<<" subgroup_operations="<<sg.supportedOperations<<" max_shared_bytes="<<p.limits.maxComputeSharedMemorySize<<" max_storage_bytes="<<p.limits.maxStorageBufferRange<<" max_workgroup_invocations="<<p.limits.maxComputeWorkGroupInvocations<<"\n";
        if(has(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME)||api>=VK_API_VERSION_1_3){
            VkPhysicalDeviceSubgroupSizeControlFeaturesEXT sf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT};VkPhysicalDeviceFeatures2 ff{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};ff.pNext=&sf;vkGetPhysicalDeviceFeatures2(devs[i],&ff);
            VkPhysicalDeviceSubgroupSizeControlPropertiesEXT sp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT};VkPhysicalDeviceProperties2 xp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};xp.pNext=&sp;vkGetPhysicalDeviceProperties2(devs[i],&xp);
            std::cout<<"adapter_index="<<i<<" subgroup_size_control="<<sf.subgroupSizeControl<<" full_subgroups="<<sf.computeFullSubgroups<<" subgroup_min="<<sp.minSubgroupSize<<" subgroup_max="<<sp.maxSubgroupSize<<" subgroup_required_compute="<<bool(sp.requiredSubgroupSizeStages&VK_SHADER_STAGE_COMPUTE_BIT)<<"\n";
        }
        {   // Apex V4.2 Phoenix dispatcher view of this adapter (identity only; no device is created).
            std::string note;auto prof=phoenix::detect(p.vendorID,p.deviceID,p.deviceName,"auto",note);
            std::string pci="unavailable";
            if(has(VK_EXT_PCI_BUS_INFO_EXTENSION_NAME)){VkPhysicalDevicePCIBusInfoPropertiesEXT bus{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};VkPhysicalDeviceProperties2 bp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};bp.pNext=&bus;vkGetPhysicalDeviceProperties2(devs[i],&bp);std::ostringstream o;o<<std::hex<<std::setfill('0')<<std::setw(4)<<bus.pciDomain<<':'<<std::setw(2)<<bus.pciBus<<':'<<std::setw(2)<<bus.pciDevice<<'.'<<bus.pciFunction;pci=o.str();}
            std::string drvName="unavailable",drvInfo="unavailable";uint32_t drvId=0;
            if(api>=VK_API_VERSION_1_2){VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};VkPhysicalDeviceProperties2 dp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};dp.pNext=&drv;vkGetPhysicalDeviceProperties2(devs[i],&dp);drvId=drv.driverID;drvName=drv.driverName;drvInfo=drv.driverInfo;}
            std::cout<<"adapter_index="<<i<<" phoenix_arch="<<prof.key<<" phoenix_detection="<<prof.detection<<" phoenix_gfx="<<prof.gfx<<" phoenix_cus="<<prof.cus
                     <<" phoenix_nominal_fp32_tflops="<<prof.fp32Tflops<<" phoenix_nominal_fp16_tflops="<<prof.fp16Tflops<<" phoenix_nominal_memory_gbs="<<prof.memoryGBs
                     <<" phoenix_infinity_cache_mib="<<prof.infinityCacheMiB<<" pci_location="<<pci<<" driver_id="<<drvId<<" driver_name=\""<<drvName<<"\" driver_info=\""<<drvInfo<<"\"\n";
        }
#ifdef VK_KHR_cooperative_matrix
        bool cm=has(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};VkPhysicalDeviceFeatures2 ff{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};ff.pNext=&cf;
        if(cm)vkGetPhysicalDeviceFeatures2(devs[i],&ff);
        auto get=reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(vkGetInstanceProcAddr(inst,"vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
        uint32_t count=0;bool tuple=false;
        if(cm&&cf.cooperativeMatrix&&get&&get(devs[i],&count,nullptr)==VK_SUCCESS&&count<=4096){
            std::vector<VkCooperativeMatrixPropertiesKHR> modes(count);for(auto& x:modes)x.sType=VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
            if(get(devs[i],&count,modes.data())==VK_SUCCESS)for(uint32_t j=0;j<count;++j){const auto& x=modes[j];
                tuple|=x.MSize==16&&x.NSize==16&&x.KSize==16&&x.scope==VK_SCOPE_SUBGROUP_KHR&&x.AType==VK_COMPONENT_TYPE_FLOAT16_KHR&&x.BType==VK_COMPONENT_TYPE_FLOAT16_KHR&&x.CType==VK_COMPONENT_TYPE_FLOAT32_KHR&&x.ResultType==VK_COMPONENT_TYPE_FLOAT32_KHR&&!x.saturatingAccumulation;
                std::cout<<"adapter_index="<<i<<" coop_m="<<x.MSize<<" coop_n="<<x.NSize<<" coop_k="<<x.KSize<<" coop_a="<<x.AType<<" coop_b="<<x.BType<<" coop_c="<<x.CType<<" coop_result="<<x.ResultType<<" coop_scope="<<x.scope<<"\n";
            }
        }
        std::cout<<"adapter_index="<<i<<" cooperative_matrix_headers=1 cooperative_matrix_feature="<<bool(cf.cooperativeMatrix)<<" matrix_fp16_16x16x16_tuple="<<tuple<<"\n";
#else
        std::cout<<"adapter_index="<<i<<" cooperative_matrix_headers=0\n";
#endif
        for(uint32_t j=0;j<m.memoryProperties.memoryHeapCount;++j){
            const auto& h=m.memoryProperties.memoryHeaps[j];
            std::cout<<"adapter_index="<<i<<" heap="<<j<<" local="<<bool(h.flags&VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)<<" heap_bytes="<<h.size;
            if(budget)std::cout<<" driver_budget_bytes="<<b.heapBudget[j]<<" process_usage_bytes="<<b.heapUsage[j];
            std::cout<<"\n";
        }
    }
    vkDestroyInstance(inst,nullptr);return 0;
}
