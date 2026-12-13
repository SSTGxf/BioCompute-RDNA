#include <vulkan/vulkan.h>
#include <iostream>
#include <vector>
#include <cstring>
#include <cstdint>
int main(){
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};ai.pApplicationName="BioCompute 0.9.5.1";ai.apiVersion=VK_API_VERSION_1_1;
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
        for(const auto& x:extensions){if(!std::strcmp(x.extensionName,VK_EXT_MEMORY_BUDGET_EXTENSION_NAME))budget=true;if(!std::strcmp(x.extensionName,VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME))halfExt=true;}
        VkPhysicalDeviceMemoryBudgetPropertiesEXT b{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 m{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};if(budget)m.pNext=&b;
        vkGetPhysicalDeviceMemoryProperties2(devs[i],&m);
        VkPhysicalDeviceShaderFloat16Int8Features f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
        VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        if(halfExt||p.apiVersion>=VK_API_VERSION_1_2)features.pNext=&f;
        vkGetPhysicalDeviceFeatures2(devs[i],&features);
        std::cout<<"adapter_index="<<i<<" device="<<p.deviceName<<" vendor="<<p.vendorID<<" device_id="<<p.deviceID<<" driver="<<p.driverVersion<<" api_version="<<p.apiVersion<<" native_fp16_available="<<f.shaderFloat16<<" memory_budget_available="<<budget<<"\n";
        for(uint32_t j=0;j<m.memoryProperties.memoryHeapCount;++j){
            const auto& h=m.memoryProperties.memoryHeaps[j];
            std::cout<<"adapter_index="<<i<<" heap="<<j<<" local="<<bool(h.flags&VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)<<" heap_bytes="<<h.size;
            if(budget)std::cout<<" driver_budget_bytes="<<b.heapBudget[j]<<" process_usage_bytes="<<b.heapUsage[j];
            std::cout<<"\n";
        }
    }
    vkDestroyInstance(inst,nullptr);return 0;
}
