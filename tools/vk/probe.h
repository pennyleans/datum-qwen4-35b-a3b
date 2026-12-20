/* Small, synchronous Vulkan compute harness. Only the test buffers are
 * mapped. Each dispatch finishes before we reuse them. */
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void fail(const char *reason) {
    fprintf(stderr, "Vulkan refused: %s\n", reason);
    exit(2);
}
#define VK(call) do { VkResult rc = (call); if (rc != VK_SUCCESS) { \
    fprintf(stderr, "%s failed (%d)\n", #call, (int)rc); exit(2); } } while (0)

enum { CAPACITY = 8*1024*1024 };
typedef struct {
    VkInstance instance;
    VkPhysicalDevice physical;
    VkDevice dev;
    VkQueue queue;
    VkCommandPool commands;
    VkCommandBuffer cmd;
    VkDescriptorPool pool;
    VkDescriptorSetLayout bindings;
    VkDescriptorSet set;
    VkPipelineLayout layout;
    VkPipeline pipeline;
    VkDeviceMemory mem;
    VkBuffer buffer;
    VkBuffer upload;
    VkBufferCopy copy;
    uint32_t *input, *output;
} Probe;

typedef struct { uint32_t op, n, q, d; } Params;

static void open_probe(Probe *p, const char *path, int mask_fma) {
    VkApplicationInfo app = {.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion=VK_API_VERSION_1_2};
    VkInstanceCreateInfo ic = {.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo=&app};
    VK(vkCreateInstance(&ic, NULL, &p->instance));
    uint32_t count = 0;
    VK(vkEnumeratePhysicalDevices(p->instance, &count, NULL));
    if (count != 1) fail("expose exactly one GPU");
    VkPhysicalDevice gpu;
    VK(vkEnumeratePhysicalDevices(p->instance, &count, &gpu));
    p->physical = gpu;
    VkPhysicalDeviceFloatControlsProperties fc = {.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES};
    VkPhysicalDeviceProperties2 prop = {.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext=&fc};
    vkGetPhysicalDeviceProperties2(gpu, &prop);
    VkPhysicalDeviceProperties *info = &prop.properties;
    printf("GPU %s vendor %04x device %04x driver %08x API %u.%u.%u\n",
           info->deviceName, info->vendorID, info->deviceID, info->driverVersion,
           VK_VERSION_MAJOR(info->apiVersion), VK_VERSION_MINOR(info->apiVersion), VK_VERSION_PATCH(info->apiVersion));
    if (info->apiVersion < VK_API_VERSION_1_2 ||
        (info->deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
         info->deviceType != VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU)) fail("requires a Vulkan 1.2 GPU");
    VK(vkEnumerateDeviceExtensionProperties(gpu, NULL, &count, NULL));
    VkExtensionProperties *ext = calloc(count, sizeof *ext);
    if (!ext) fail("extension list");
    VK(vkEnumerateDeviceExtensionProperties(gpu, NULL, &count, ext));
    const char *name = VK_KHR_SHADER_FMA_EXTENSION_NAME;
    int found = 0;
    for (uint32_t i = 0; i < count; i++) found |= !strcmp(ext[i].extensionName, name);
    free(ext);
    if (!found) fail("missing VK_KHR_shader_fma");
    VkPhysicalDeviceShaderFmaFeaturesKHR fma = {.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FMA_FEATURES_KHR};
    VkPhysicalDeviceFeatures2 ft = {.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext=&fma};
    vkGetPhysicalDeviceFeatures2(gpu, &ft);
    printf("F32 FMA=%u RTE=%u signed-zero/inf/nan=%u denorm-preserve=%u int64=%u\n",
           fma.shaderFmaFloat32, fc.shaderRoundingModeRTEFloat32, fc.shaderSignedZeroInfNanPreserveFloat32,
           fc.shaderDenormPreserveFloat32, ft.features.shaderInt64);
    if (!fma.shaderFmaFloat32 || mask_fma) fail("missing shaderFmaFloat32");
    if (!ft.features.shaderInt64 || !fc.shaderRoundingModeRTEFloat32 ||
        !fc.shaderSignedZeroInfNanPreserveFloat32) fail("missing float controls or shaderInt64");

    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, NULL);
    VkQueueFamilyProperties *qp = calloc(count, sizeof *qp);
    if (!qp) fail("queue list");
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, qp);
    uint32_t family = 0;
    while (family < count && !(qp[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) family++;
    free(qp);
    if (family == count) fail("no compute queue");
    float priority = 1;
    VkDeviceQueueCreateInfo qc = {.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex=family,
                                  .queueCount=1, .pQueuePriorities=&priority};
    fma.shaderFmaFloat16 = fma.shaderFmaFloat64 = VK_FALSE;
    VkPhysicalDeviceFeatures enabled = {.shaderInt64=VK_TRUE};
    VkDeviceCreateInfo dc = {.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext=&fma, .pEnabledFeatures=&enabled,
        .queueCreateInfoCount=1, .pQueueCreateInfos=&qc, .enabledExtensionCount=1, .ppEnabledExtensionNames=&name};
    VK(vkCreateDevice(gpu, &dc, NULL, &p->dev));
    vkGetDeviceQueue(p->dev, family, 0, &p->queue);
    VkBufferCreateInfo bc = {.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size=2*CAPACITY,
                             .usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT};
    VK(vkCreateBuffer(p->dev, &bc, NULL, &p->buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(p->dev, p->buffer, &req);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(gpu, &mp);
    uint32_t flags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    uint32_t mt = 0;
    while (mt < mp.memoryTypeCount && (!(req.memoryTypeBits & (1u << mt)) ||
            (mp.memoryTypes[mt].propertyFlags & flags) != flags)) mt++;
    if (mt == mp.memoryTypeCount) fail("no coherent test memory");
    VkMemoryAllocateInfo alloc = {.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize=req.size, .memoryTypeIndex=mt};
    VK(vkAllocateMemory(p->dev, &alloc, NULL, &p->mem));
    VK(vkBindBufferMemory(p->dev, p->buffer, p->mem, 0));
    void *map;
    VK(vkMapMemory(p->dev, p->mem, 0, VK_WHOLE_SIZE, 0, &map));
    p->input = map;
    p->output = p->input + CAPACITY/4;
    VkDescriptorSetLayoutBinding binds[3];
    for (uint32_t i = 0; i < 3; i++)
        binds[i] = (VkDescriptorSetLayoutBinding){i,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,NULL};
    VkDescriptorSetLayoutCreateInfo sl = {.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                          .bindingCount=3,.pBindings=binds};
    VK(vkCreateDescriptorSetLayout(p->dev, &sl, NULL, &p->bindings));
    VkDescriptorPoolSize size = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
    VkDescriptorPoolCreateInfo pool = {.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,.maxSets=1,
                                       .poolSizeCount=1,.pPoolSizes=&size};
    VK(vkCreateDescriptorPool(p->dev, &pool, NULL, &p->pool));
    VkDescriptorSetAllocateInfo sets = {.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool=p->pool,.descriptorSetCount=1,.pSetLayouts=&p->bindings};
    VK(vkAllocateDescriptorSets(p->dev, &sets, &p->set));
    for (uint32_t i = 0; i < 2; i++) {
        VkDescriptorBufferInfo bi = {p->buffer, i*CAPACITY, CAPACITY};
        VkWriteDescriptorSet w = {.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet=p->set, .dstBinding=i,
            .descriptorCount=1, .descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo=&bi};
        vkUpdateDescriptorSets(p->dev, 1, &w, 0, NULL);
    }
    VkPushConstantRange range = {VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(Params)};
    VkPipelineLayoutCreateInfo lc = {.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount=1,.pSetLayouts=&p->bindings,.pushConstantRangeCount=1,.pPushConstantRanges=&range};
    VK(vkCreatePipelineLayout(p->dev, &lc, NULL, &p->layout));
    FILE *file = fopen(path, "rb");
    if (!file || fseek(file, 0, SEEK_END)) fail("cannot read shader");
    long len = ftell(file);
    if (len < 20 || len > CAPACITY || len % 4) fail("bad shader size");
    rewind(file);
    uint32_t *code = malloc((size_t)len);
    if (!code || fread(code, 1, (size_t)len, file) != (size_t)len) fail("short shader");
    fclose(file);
    VkShaderModuleCreateInfo sm = {.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize=(size_t)len, .pCode=code};
    VkShaderModule module;
    VK(vkCreateShaderModule(p->dev, &sm, NULL, &module));
    free(code);
    VkComputePipelineCreateInfo pc = {.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout=p->layout,
        .stage={.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,.stage=VK_SHADER_STAGE_COMPUTE_BIT,
                .module=module,.pName="main"}};
    VK(vkCreateComputePipelines(p->dev, VK_NULL_HANDLE, 1, &pc, NULL, &p->pipeline));
    vkDestroyShaderModule(p->dev, module, NULL);
    VkCommandPoolCreateInfo cp = {.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex=family};
    VK(vkCreateCommandPool(p->dev, &cp, NULL, &p->commands));
    VkCommandBufferAllocateInfo cb = {.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                      .commandPool=p->commands, .commandBufferCount=1};
    VK(vkAllocateCommandBuffers(p->dev, &cb, &p->cmd));
}

static void dispatch(Probe *p, Params params, uint32_t groups, size_t words) {
    if (!groups || words > CAPACITY/4) fail("test extent");
    memset(p->output, 0xff, words*4);
    VK(vkResetCommandPool(p->dev, p->commands, 0));
    VkCommandBufferBeginInfo begin = {.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK(vkBeginCommandBuffer(p->cmd, &begin));
    if (p->upload) {
        vkCmdCopyBuffer(p->cmd, p->buffer, p->upload, 1, &p->copy);
        VkMemoryBarrier ready = {.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask=VK_ACCESS_SHADER_READ_BIT};
        vkCmdPipelineBarrier(p->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &ready, 0, NULL, 0, NULL);
        p->upload = VK_NULL_HANDLE;
    }
    vkCmdBindPipeline(p->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipeline);
    vkCmdBindDescriptorSets(p->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout, 0, 1, &p->set, 0, NULL);
    vkCmdPushConstants(p->cmd, p->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof params, &params);
    vkCmdDispatch(p->cmd, groups, 1, 1);
    VkMemoryBarrier mb = {.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT,
                          .dstAccessMask=VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(p->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                         1, &mb, 0, NULL, 0, NULL);
    VK(vkEndCommandBuffer(p->cmd));
    VkSubmitInfo sub = {.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount=1, .pCommandBuffers=&p->cmd};
    VK(vkQueueSubmit(p->queue, 1, &sub, VK_NULL_HANDLE));
    VK(vkQueueWaitIdle(p->queue));
}

static void close_probe(Probe *p) {
    vkDestroyCommandPool(p->dev, p->commands, NULL);
    vkDestroyPipeline(p->dev, p->pipeline, NULL);
    vkDestroyPipelineLayout(p->dev, p->layout, NULL);
    vkDestroyDescriptorPool(p->dev, p->pool, NULL);
    vkDestroyDescriptorSetLayout(p->dev, p->bindings, NULL);
    vkUnmapMemory(p->dev, p->mem);
    vkDestroyBuffer(p->dev, p->buffer, NULL);
    vkFreeMemory(p->dev, p->mem, NULL);
    vkDestroyDevice(p->dev, NULL);
    vkDestroyInstance(p->instance, NULL);
}
