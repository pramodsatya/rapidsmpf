/**
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

#include <dlfcn.h>
#include <nvml.h>
#include <unistd.h>

#ifdef RAPIDSMPF_HAVE_HWLOC
#include <hwloc.h>
#endif

#include <rapidsmpf/topology_discovery.hpp>

namespace fs = std::filesystem;

namespace rapidsmpf {

namespace {

// Runtime NVML loader to avoid link-time dependency on CUDA::nvml
struct NvmlLoader {
    void* handle = nullptr;

    // Function pointers
    nvmlReturn_t (*p_nvmlInit_v2)() = nullptr;
    nvmlReturn_t (*p_nvmlShutdown)() = nullptr;
    nvmlReturn_t (*p_nvmlDeviceGetCount_v2)(unsigned int*) = nullptr;
    nvmlReturn_t (*p_nvmlDeviceGetHandleByIndex_v2)(unsigned int, nvmlDevice_t*) =
        nullptr;
    nvmlReturn_t (*p_nvmlDeviceGetName)(nvmlDevice_t, char*, unsigned int) = nullptr;
    nvmlReturn_t (*p_nvmlDeviceGetPciInfo_v3)(nvmlDevice_t, nvmlPciInfo_t*) = nullptr;
    nvmlReturn_t (*p_nvmlDeviceGetUUID)(nvmlDevice_t, char*, unsigned int) = nullptr;
    const char* (*p_nvmlErrorString)(nvmlReturn_t) = nullptr;
    
    // GPU topology and NVLink function pointers
    nvmlReturn_t (*p_nvmlDeviceGetTopologyCommonAncestor)(nvmlDevice_t, nvmlDevice_t, nvmlGpuTopologyLevel_t*) = nullptr;
    nvmlReturn_t (*p_nvmlDeviceGetNvLinkState)(nvmlDevice_t, unsigned int, nvmlEnableState_t*) = nullptr;
    nvmlReturn_t (*p_nvmlDeviceGetNvLinkRemotePciInfo_v2)(nvmlDevice_t, unsigned int, nvmlPciInfo_t*) = nullptr;
    nvmlReturn_t (*p_nvmlDeviceGetP2PStatus)(nvmlDevice_t, nvmlDevice_t, nvmlGpuP2PCapsIndex_t, nvmlGpuP2PStatus_t*) = nullptr;

    NvmlLoader() {
        load();
    }

    ~NvmlLoader() {
        if (handle) {
            dlclose(handle);
        }
    }

    void load() {
        // Try the SONAME first, then the unversioned name as a fallback
        handle = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!handle) {
            handle = dlopen("libnvidia-ml.so", RTLD_LAZY | RTLD_LOCAL);
        }
        if (!handle) {
            return;
        }

        p_nvmlInit_v2 =
            reinterpret_cast<nvmlReturn_t (*)()>(dlsym(handle, "nvmlInit_v2"));
        p_nvmlShutdown =
            reinterpret_cast<nvmlReturn_t (*)()>(dlsym(handle, "nvmlShutdown"));
        p_nvmlDeviceGetCount_v2 = reinterpret_cast<nvmlReturn_t (*)(unsigned int*)>(
            dlsym(handle, "nvmlDeviceGetCount_v2")
        );
        p_nvmlDeviceGetHandleByIndex_v2 =
            reinterpret_cast<nvmlReturn_t (*)(unsigned int, nvmlDevice_t*)>(
                dlsym(handle, "nvmlDeviceGetHandleByIndex_v2")
            );
        p_nvmlDeviceGetName =
            reinterpret_cast<nvmlReturn_t (*)(nvmlDevice_t, char*, unsigned int)>(
                dlsym(handle, "nvmlDeviceGetName")
            );
        p_nvmlDeviceGetPciInfo_v3 =
            reinterpret_cast<nvmlReturn_t (*)(nvmlDevice_t, nvmlPciInfo_t*)>(
                dlsym(handle, "nvmlDeviceGetPciInfo_v3")
            );
        p_nvmlDeviceGetUUID =
            reinterpret_cast<nvmlReturn_t (*)(nvmlDevice_t, char*, unsigned int)>(
                dlsym(handle, "nvmlDeviceGetUUID")
            );
        p_nvmlErrorString = reinterpret_cast<const char* (*)(nvmlReturn_t)>(
            dlsym(handle, "nvmlErrorString")
        );
        
        // GPU topology and NVLink functions (optional, for enhanced functionality)
        p_nvmlDeviceGetTopologyCommonAncestor = 
            reinterpret_cast<nvmlReturn_t (*)(nvmlDevice_t, nvmlDevice_t, nvmlGpuTopologyLevel_t*)>(
                dlsym(handle, "nvmlDeviceGetTopologyCommonAncestor")
            );
        p_nvmlDeviceGetNvLinkState = 
            reinterpret_cast<nvmlReturn_t (*)(nvmlDevice_t, unsigned int, nvmlEnableState_t*)>(
                dlsym(handle, "nvmlDeviceGetNvLinkState")
            );
        p_nvmlDeviceGetNvLinkRemotePciInfo_v2 = 
            reinterpret_cast<nvmlReturn_t (*)(nvmlDevice_t, unsigned int, nvmlPciInfo_t*)>(
                dlsym(handle, "nvmlDeviceGetNvLinkRemotePciInfo_v2")
            );
        p_nvmlDeviceGetP2PStatus = 
            reinterpret_cast<nvmlReturn_t (*)(nvmlDevice_t, nvmlDevice_t, nvmlGpuP2PCapsIndex_t, nvmlGpuP2PStatus_t*)>(
                dlsym(handle, "nvmlDeviceGetP2PStatus")
            );
        
        // If any required symbol is missing, treat NVML as unavailable
        if (!p_nvmlInit_v2 || !p_nvmlShutdown || !p_nvmlDeviceGetCount_v2
            || !p_nvmlDeviceGetHandleByIndex_v2 || !p_nvmlDeviceGetName
            || !p_nvmlDeviceGetPciInfo_v3 || !p_nvmlDeviceGetUUID || !p_nvmlErrorString)
        {
            dlclose(handle);
            handle = nullptr;
            p_nvmlInit_v2 = nullptr;
            p_nvmlShutdown = nullptr;
            p_nvmlDeviceGetCount_v2 = nullptr;
            p_nvmlDeviceGetHandleByIndex_v2 = nullptr;
            p_nvmlDeviceGetName = nullptr;
            p_nvmlDeviceGetPciInfo_v3 = nullptr;
            p_nvmlDeviceGetUUID = nullptr;
            p_nvmlErrorString = nullptr;
            p_nvmlDeviceGetTopologyCommonAncestor = nullptr;
            p_nvmlDeviceGetNvLinkState = nullptr;
            p_nvmlDeviceGetNvLinkRemotePciInfo_v2 = nullptr;
            p_nvmlDeviceGetP2PStatus = nullptr;
        }
    }

    [[nodiscard]] bool available() const {
        return handle && p_nvmlInit_v2 && p_nvmlShutdown && p_nvmlDeviceGetCount_v2
               && p_nvmlDeviceGetHandleByIndex_v2 && p_nvmlDeviceGetName
               && p_nvmlDeviceGetPciInfo_v3 && p_nvmlDeviceGetUUID && p_nvmlErrorString;
    }
};

NvmlLoader& get_nvml_loader() {
    static NvmlLoader loader;
    return loader;
}

/**
 * @brief Network device with topology information.
 */
struct NetworkDeviceWithTopology {
    std::string name;
    int numa_node;
    std::string pci_bus_id;
    std::string device_type;
    bool is_up;
    std::string link_speed;
};

/**
 * @brief Read a file and return its content.
 *
 * Attempts to open and read the file at @p path. If the file cannot be opened or
 * read, returns an empty string. On success, returns the full contents with a
 * single trailing '\n' removed if present.
 *
 * @param path File to read.
 * @return File content on success; empty string on failure.
 */
std::string read_file_content(std::string const& path) {
    std::ifstream file(path);
    if (!file.is_open()) {
        return "";
    }
    std::stringstream buffer;
    buffer << file.rdbuf();
    std::string content = buffer.str();
    // Trim trailing newline
    if (!content.empty() && content.back() == '\n') {
        content.pop_back();
    }
    return content;
}

/**
 * @brief Parse a CPU list string into a vector of core ids.
 *
 * Accepts formats like "0-31,128-159" or comma-separated single cores. If @p cpulist
 * is empty, returns an empty vector.
 *
 * @param cpulist CPU list string (e.g., "0-31,128-159").
 * @return Vector of CPU core ids; empty if @p cpulist is empty.
 * @throw std::invalid_argument or std::out_of_range if tokens are malformed and cannot be
 * parsed with std::stoi.
 */
std::vector<int> parse_cpu_list(std::string const& cpulist) {
    std::vector<int> cores;
    if (cpulist.empty()) {
        return cores;
    }

    std::istringstream iss(cpulist);
    std::string token;
    while (std::getline(iss, token, ',')) {
        size_t dash_pos = token.find('-');
        if (dash_pos != std::string::npos) {
            // Range, e.g., "0-31"
            int start = std::stoi(token.substr(0, dash_pos));
            int end = std::stoi(token.substr(dash_pos + 1));
            for (int i = start; i <= end; ++i) {
                cores.push_back(i);
            }
        } else {
            // Single core, e.g., "5"
            cores.push_back(std::stoi(token));
        }
    }
    return cores;
}

/**
 * @brief Normalize PCI bus ID to standard format.
 *
 * Converts the domain to 4 hex digits and lowercases the entire string. If the input
 * does not contain a colon (unexpected format), the input is returned unchanged.
 *
 * @param pci_bus_id PCI bus ID to normalize.
 * @return Normalized PCI bus ID in format (0000:06:00.0); unchanged on unrecognized
 * input.
 */
std::string normalize_pci_bus_id(std::string const& pci_bus_id) {
    // NVML may return format like "00000000:0A:00.0" but /sys uses "0000:0a:00.0"
    // Find the first colon and take the last 4 hex digits before it as domain
    size_t colon_pos = pci_bus_id.find(':');
    if (colon_pos == std::string::npos) {
        return pci_bus_id;
    }
    std::string domain = pci_bus_id.substr(0, colon_pos);
    if (domain.length() > 4) {
        domain = domain.substr(domain.length() - 4);
    }

    // Convert to lowercase
    std::string normalized_id = domain + pci_bus_id.substr(colon_pos);
    std::ranges::transform(normalized_id, normalized_id.begin(), ::tolower);

    return normalized_id;
}

/**
 * @brief Get NUMA node from /sys for a PCI device.
 *
 * Reads /sys/bus/pci/devices/<pci>/numa_node. If the file is missing, empty, or
 * cannot be parsed as an integer, returns -1.
 *
 * @param pci_bus_id PCI bus ID of the device.
 * @return NUMA node number on success; -1 if unavailable.
 */
int get_numa_node_from_sys(std::string const& pci_bus_id) {
    std::string normalized_id = normalize_pci_bus_id(pci_bus_id);
    std::string path = "/sys/bus/pci/devices/" + normalized_id + "/numa_node";
    std::string content = read_file_content(path);
    if (content.empty()) {
        return -1;
    }
    try {
        return std::stoi(content);
    } catch (...) {
        return -1;
    }
}

/**
 * @brief Get CPU affinity list from /sys for a PCI device.
 *
 * Reads /sys/bus/pci/devices/<pci>/local_cpulist and returns the file content as-is
 * (with any trailing newline trimmed). If the file is missing or unreadable, returns
 * an empty string.
 *
 * @param pci_bus_id PCI bus ID of the device.
 * @return CPU affinity list string; empty on failure.
 */
std::string get_cpu_affinity_from_sys(std::string const& pci_bus_id) {
    std::string normalized_id = normalize_pci_bus_id(pci_bus_id);
    std::string path = "/sys/bus/pci/devices/" + normalized_id + "/local_cpulist";
    return read_file_content(path);
}

/**
 * @brief Get PCI bus ID from a device directory in /sys.
 *
 * Resolves <device_path>/device symlink and returns its basename (e.g., "0000:06:00.0").
 * Returns an empty string if the symlink does not exist or cannot be resolved.
 *
 * @param device_path Path to the device in /sys.
 * @return PCI bus ID of the device; empty string if not available.
 */
std::string get_pci_bus_id_from_device(std::string const& device_path) {
    fs::path device_link = fs::path(device_path) / "device";
    if (!fs::exists(device_link)) {
        return "";
    }

    try {
        fs::path real_path = fs::canonical(device_link);
        return real_path.filename().string();
    } catch (...) {
        return "";
    }
}

/**
 * @brief Parse PCI bus number from a PCI ID string.
 *
 * Expects format domain:bus:device.function (e.g., "0000:06:00.0"). If parsing fails
 * or the expected separators are missing, returns -1.
 *
 * @param pci_id PCI ID string.
 * @return PCI bus number (integer) on success; -1 on failure.
 */
int get_pci_bus_number(std::string const& pci_id) {
    size_t first_colon = pci_id.find(':');
    if (first_colon == std::string::npos) {
        return -1;
    }

    size_t second_colon = pci_id.find(':', first_colon + 1);
    if (second_colon == std::string::npos) {
        return -1;
    }

    std::string bus_str = pci_id.substr(first_colon + 1, second_colon - first_colon - 1);
    try {
        return std::stoi(bus_str, nullptr, 16);
    } catch (...) {
        return -1;
    }
}

/**
 * @brief Get PCIe path type between two devices by analyzing /sys topology.
 *
 * Uses NUMA node comparison and PCI bus number proximity as a heuristic. If either
 * device's bus cannot be parsed, falls back to PHB. If NUMA nodes differ (and are
 * known), returns SYS.
 *
 * @param gpu_pci_id PCI bus ID of the GPU device.
 * @param nic_pci_id PCI bus ID of the NIC device.
 * @return Path type (PIX, PXB, PHB, NODE, or SYS); PHB when indeterminate.
 */
PciePathType get_pcie_path_type(
    std::string const& gpu_pci_id, std::string const& nic_pci_id
) {
    std::string gpu_norm = normalize_pci_bus_id(gpu_pci_id);
    std::string nic_norm = normalize_pci_bus_id(nic_pci_id);

    // Read NUMA nodes
    int gpu_numa = -1, nic_numa = -1;
    std::string gpu_numa_str =
        read_file_content("/sys/bus/pci/devices/" + gpu_norm + "/numa_node");
    std::string nic_numa_str =
        read_file_content("/sys/bus/pci/devices/" + nic_norm + "/numa_node");

    if (!gpu_numa_str.empty()) {
        gpu_numa = std::stoi(gpu_numa_str);
    }
    if (!nic_numa_str.empty()) {
        nic_numa = std::stoi(nic_numa_str);
    }

    // If different NUMA nodes, it's a SYS connection
    if (gpu_numa != nic_numa && gpu_numa >= 0 && nic_numa >= 0) {
        return PciePathType::SYS;
    }

    // Use PCI bus number proximity as a heuristic for connection quality
    // Devices on nearby PCI buses are typically on the same PCIe root complex
    int gpu_bus = get_pci_bus_number(gpu_pci_id);
    int nic_bus = get_pci_bus_number(nic_pci_id);

    if (gpu_bus < 0 || nic_bus < 0) {
        // Can't determine, assume PHB
        return PciePathType::PHB;
    }

    int bus_distance = std::abs(gpu_bus - nic_bus);

    // Heuristic based on PCI bus proximity:
    // - Very close buses (distance <= 2): likely PIX (single bridge)
    // - Moderate distance (3-10): likely PHB (host bridge)
    // - Large distance (>10): likely NODE or worse

    if (bus_distance <= 2) {
        return PciePathType::PIX;
    } else if (bus_distance <= 10) {
        return PciePathType::PHB;
    } else {
        return PciePathType::NODE;
    }
}

/**
 * @brief Get CPU model name using hwloc or fallback to /proc/cpuinfo.
 *
 * Tries hwloc first for CPU information, falls back to /proc/cpuinfo parsing.
 * Returns an empty string if neither method succeeds.
 *
 * @return CPU model name string; empty if unavailable.
 */
std::string get_cpu_type() {
#ifdef RAPIDSMPF_HAVE_HWLOC
    hwloc_topology_t topology;
    if (hwloc_topology_init(&topology) == 0) {
        if (hwloc_topology_load(topology) == 0) {
            // Try to get CPU vendor and model from Package level
            hwloc_obj_t package = hwloc_get_obj_by_type(topology, HWLOC_OBJ_PACKAGE, 0);
            if (package && package->infos) {
                std::string cpu_info;
                const char* vendor = nullptr;
                const char* model = nullptr;
                
                for (unsigned i = 0; i < package->infos_count; i++) {
                    if (strcmp(package->infos[i].name, "CPUVendor") == 0) {
                        vendor = package->infos[i].value;
                    } else if (strcmp(package->infos[i].name, "CPUModel") == 0) {
                        model = package->infos[i].value;
                    }
                }
                
                if (vendor && model) {
                    cpu_info = std::string(vendor) + " " + std::string(model);
                    hwloc_topology_destroy(topology);
                    return cpu_info;
                }
            }
        }
        hwloc_topology_destroy(topology);
    }
#endif

    // Fallback to /proc/cpuinfo parsing
    std::ifstream file("/proc/cpuinfo");
    if (!file.is_open()) {
        return "";
    }

    std::string line;
    while (std::getline(file, line)) {
        if (line.starts_with("model name")) {
            size_t colon_pos = line.find(':');
            if (colon_pos != std::string::npos && colon_pos + 1 < line.length()) {
                std::string model = line.substr(colon_pos + 1);
                // Trim leading and trailing whitespace
                model.erase(0, model.find_first_not_of(" \t"));
                model.erase(model.find_last_not_of(" \t") + 1);
                return model;
            }
        }
    }
    return "";
}

/**
 * @brief Get total number of CPU cores using hwloc or fallback to /proc/cpuinfo.
 *
 * Tries hwloc first for accurate core counting, falls back to /proc/cpuinfo parsing.
 * Returns 0 if neither method succeeds.
 *
 * @return Total number of CPU cores; 0 if unavailable.
 */
int get_num_cpu_cores() {
#ifdef RAPIDSMPF_HAVE_HWLOC
    hwloc_topology_t topology;
    if (hwloc_topology_init(&topology) == 0) {
        if (hwloc_topology_load(topology) == 0) {
            // Get logical processors (includes hyperthreading)
            int logical_cores = hwloc_get_nbobjs_by_type(topology, HWLOC_OBJ_PU);
            hwloc_topology_destroy(topology);
            if (logical_cores > 0) {
                return logical_cores;
            }
        } else {
            hwloc_topology_destroy(topology);
        }
    }
#endif

    // Fallback to /proc/cpuinfo parsing
    std::ifstream file("/proc/cpuinfo");
    if (!file.is_open()) {
        return 0;
    }

    int core_count = 0;
    std::string line;
    while (std::getline(file, line)) {
        if (line.starts_with("processor")) {
            core_count++;
        }
    }
    return core_count;
}

/**
 * @brief Get network interface operational state and speed.
 *
 * Checks if the network interface is up and gets basic link speed information.
 *
 * @param interface_name Network interface name (e.g., "ens1f0").
 * @return Tuple of (is_up, link_speed).
 */
std::tuple<bool, std::string> get_network_interface_info(std::string const& interface_name) {
    std::string operstate_path = "/sys/class/net/" + interface_name + "/operstate";
    std::string speed_path = "/sys/class/net/" + interface_name + "/speed";
    
    std::string operstate = read_file_content(operstate_path);
    std::string speed_str = read_file_content(speed_path);
    
    bool is_up = (operstate == "up");
    std::string link_speed = "Unknown";
    
    if (!speed_str.empty() && speed_str != "-1") {
        try {
            int speed_mbps = std::stoi(speed_str);
            if (speed_mbps >= 1000) {
                link_speed = std::to_string(speed_mbps / 1000) + " Gb/s";
            } else {
                link_speed = std::to_string(speed_mbps) + " Mb/s";
            }
        } catch (...) {
            link_speed = "Unknown";
        }
    }
    
    return {is_up, link_speed};
}

/**
 * @brief Discover network devices (InfiniBand/RoCE and Ethernet).
 *
 * Scans /sys/class/infiniband and /sys/class/net for network devices.
 * If the directory does not exist or an error occurs during iteration, returns an
 * empty vector (a warning is logged for iteration errors).
 *
 * @return Vector of discovered network devices; empty if none or on failure.
 */
std::vector<NetworkDeviceWithTopology> discover_network_devices_with_topology() {
    std::vector<NetworkDeviceWithTopology> devices;
    
    // Discover InfiniBand devices
    std::string ib_path = "/sys/class/infiniband";
    if (fs::exists(ib_path)) {
        try {
            for (auto const& entry : fs::directory_iterator(ib_path)) {
                if (!entry.is_directory()) {
                    continue;
                }

                NetworkDeviceWithTopology dev;
                dev.name = entry.path().filename().string();
                dev.device_type = "InfiniBand";

                // Get device's NUMA node and PCI bus ID
                std::string numa_path = entry.path().string() + "/device/numa_node";
                std::string numa_str = read_file_content(numa_path);
                dev.numa_node = numa_str.empty() ? -1 : std::stoi(numa_str);
                dev.pci_bus_id = get_pci_bus_id_from_device(entry.path().string());

                // Set default values for status and speed (InfiniBand devices may not have network interfaces)
                dev.is_up = false;
                dev.link_speed = "Unknown";

                devices.push_back(dev);
            }
        } catch (std::exception const& e) {
            std::cerr << "Warning: Error discovering InfiniBand devices: " << e.what()
                      << std::endl;
        }
    }
    
    // Discover Ethernet devices
    std::string net_path = "/sys/class/net";
    if (fs::exists(net_path)) {
        try {
            for (auto const& entry : fs::directory_iterator(net_path)) {
                if (!entry.is_directory()) {
                    continue;
                }

                std::string interface_name = entry.path().filename().string();
                
                // Skip loopback and virtual interfaces
                if (interface_name == "lo" || interface_name.starts_with("vir") ||
                    interface_name.starts_with("docker") || interface_name.starts_with("br-")) {
                    continue;
                }

                // Check if it's a physical device with PCI bus ID
                std::string pci_bus_id = get_pci_bus_id_from_device(entry.path().string());
                if (pci_bus_id.empty()) {
                    continue; // Skip non-PCI devices
                }

                NetworkDeviceWithTopology dev;
                dev.name = interface_name;
                dev.device_type = "Ethernet";
                dev.pci_bus_id = pci_bus_id;

                // Get NUMA node
                int numa_node = get_numa_node_from_sys(pci_bus_id);
                dev.numa_node = numa_node;

                // Get network interface info
                auto [is_up, link_speed] = get_network_interface_info(interface_name);
                dev.is_up = is_up;
                dev.link_speed = link_speed;

                devices.push_back(dev);
            }
        } catch (std::exception const& e) {
            std::cerr << "Warning: Error discovering Ethernet devices: " << e.what()
                      << std::endl;
        }
    }

    return devices;
}

/**
 * @brief Map network devices to a GPU based on PCIe topology and NUMA proximity.
 *
 * Prefers NICs with the best (lowest) PCIe path type to the GPU. If no PCI topology
 * information is available, falls back to matching by NUMA node. If still ambiguous,
 * returns all devices. May return an empty vector when @p network_devices is empty
 * or none have PCI info.
 *
 * @param gpu_numa_node NUMA node to query.
 * @param network_devices Network devices on the system.
 * @return Vector of device names selected for the GPU; possibly empty.
 */
std::vector<std::string> map_network_devices_to_gpu(
    std::string const& gpu_pci_id,
    int gpu_numa_node,
    std::vector<NetworkDeviceInfo> const& network_devices
) {
    std::vector<std::string> mapped_devices;

    // Structure to hold NIC with its topology path type
    struct NicWithPath {
        std::string name;
        PciePathType path_type;
    };

    std::vector<NicWithPath> nics_with_paths;

    // Query topology distance for each NIC
    for (auto const& dev : network_devices) {
        if (dev.pci_bus_id.empty()) {
            continue;  // Skip devices without PCI info
        }

        NicWithPath nic;
        nic.name = dev.name;
        nic.path_type = get_pcie_path_type(gpu_pci_id, dev.pci_bus_id);

        nics_with_paths.push_back(nic);
    }

    // Find the best (lowest) path type
    if (nics_with_paths.empty()) {
        return mapped_devices;
    }

    PciePathType best_path_type = PciePathType::SYS;
    for (auto const& nic : nics_with_paths) {
        if (nic.path_type < best_path_type) {
            best_path_type = nic.path_type;
        }
    }

    // Return all NICs with the best path type
    for (auto const& nic : nics_with_paths) {
        if (nic.path_type == best_path_type) {
            mapped_devices.push_back(nic.name);
        }
    }

    // If no devices found, fall back to NUMA-based mapping
    if (mapped_devices.empty()) {
        for (auto const& dev : network_devices) {
            if (dev.numa_node == gpu_numa_node) {
                mapped_devices.push_back(dev.name);
            }
        }
    }

    // Last resort: return all devices
    if (mapped_devices.empty() && !network_devices.empty()) {
        for (auto const& dev : network_devices) {
            mapped_devices.push_back(dev.name);
        }
    }

    return mapped_devices;
}

/**
 * @brief Get system hostname.
 *
 * Returns the system hostname on success; returns an empty string if the
 * hostname cannot be determined.
 *
 * @return Hostname string, or an empty string if unavailable.
 */
std::string get_hostname() {
    std::array<char, 256> hostname{};
    if (gethostname(hostname.data(), hostname.size()) == 0) {
        return std::string(hostname.data());
    }
    return "";
}

/**
 * @brief Count NUMA nodes on the system.
 *
 * Counts subdirectories named "node*" under /sys/devices/system/node. Returns 0 if
 * the directory does not exist or cannot be iterated.
 *
 * @return Number of NUMA nodes; 0 if unavailable.
 */
int count_numa_nodes() {
    std::string numa_path = "/sys/devices/system/node";
    int count = 0;

    if (!fs::exists(numa_path)) {
        return 0;
    }

    try {
        for (auto const& entry : fs::directory_iterator(numa_path)) {
            std::string name = entry.path().filename().string();
            if (name.starts_with("node")) {  // starts with "node"
                count++;
            }
        }
    } catch (...) {
        return 0;
    }

    return count;
}

/**
 * @brief Detect GPU interconnect information between two GPUs.
 *
 * Analyzes the connection type and topology level between GPU devices using NVML APIs.
 * Determines whether GPUs are connected via NVLink or PCIe based on topology and P2P status.
 *
 * @param device1 First GPU device handle.
 * @param device2 Second GPU device handle.
 * @param nvml NVML loader instance.
 * @return Optional GpuInterconnectInfo if connection exists; nullopt otherwise.
 */
std::optional<GpuInterconnectInfo> detect_gpu_interconnect_info(nvmlDevice_t device1, nvmlDevice_t device2, NvmlLoader& nvml) {
    // Get topology level
    nvmlGpuTopologyLevel_t topology_level;
    nvmlReturn_t result = nvml.p_nvmlDeviceGetTopologyCommonAncestor(device1, device2, &topology_level);
    // Interconnect present only when there is a common ancestor
    if (result != NVML_SUCCESS) {
        return std::nullopt;
    }
    
    GpuInterconnectInfo interconnect_info;
    interconnect_info.topology_level = topology_level;
    bool is_nvlink = false;
    
    // Use direct NVLink APIs if available
    if (nvml.p_nvmlDeviceGetNvLinkState && nvml.p_nvmlDeviceGetNvLinkRemotePciInfo_v2) {
        // Get PCI info for both devices
        nvmlPciInfo_t pci_info1, pci_info2;
        if (nvml.p_nvmlDeviceGetPciInfo_v3(device1, &pci_info1) == NVML_SUCCESS &&
            nvml.p_nvmlDeviceGetPciInfo_v3(device2, &pci_info2) == NVML_SUCCESS) {
            
            // Check each NVLink on device1 to see if it connects to device2
            // GPUs have up to 12 NVLinks
            for (unsigned int link = 0; link < 12; ++link) {
                nvmlEnableState_t link_state;
                if (nvml.p_nvmlDeviceGetNvLinkState(device1, link, &link_state) == NVML_SUCCESS &&
                    link_state == NVML_FEATURE_ENABLED) {
                    
                    // Get remote device PCI info for this active link
                    nvmlPciInfo_t remote_pci;
                    if (nvml.p_nvmlDeviceGetNvLinkRemotePciInfo_v2(device1, link, &remote_pci) == NVML_SUCCESS) {
                        // Compare with device2's PCI info
                        if (std::strcmp(remote_pci.busId, pci_info2.busId) == 0) {
                            is_nvlink = true;
                            break;
                        }
                    }
                }
            }
        }
    }
    
    // Enhanced fallback detection if no NVLink found via direct APIs
    if (!is_nvlink) {
        // Primary indicators of NVLink connectivity
        if (topology_level == NVML_TOPOLOGY_INTERNAL || topology_level == NVML_TOPOLOGY_SINGLE) {
            is_nvlink = true;
        }
        // Enhanced validation: Only detect NVLink when actually functional
        else {
            // Get GPU PCI information 
            nvmlPciInfo_t pci_info1, pci_info2;
            bool have_pci_info = (nvml.p_nvmlDeviceGetPciInfo_v3(device1, &pci_info1) == NVML_SUCCESS &&
                                  nvml.p_nvmlDeviceGetPciInfo_v3(device2, &pci_info2) == NVML_SUCCESS);
            
            if (have_pci_info) {
                std::string pci1(pci_info1.busId);
                std::string pci2(pci_info2.busId);
                
                // Get NUMA nodes for both GPUs
                int numa1 = get_numa_node_from_sys(pci1);
                int numa2 = get_numa_node_from_sys(pci2);
                
                // Only consider NVLink if GPUs are on same NUMA node AND we have evidence of functionality
                if (numa1 >= 0 && numa2 >= 0 && numa1 == numa2) {
                    // Strict validation: Check P2P status to confirm NVLink is actually functional
                    bool nvlink_functional = false;
                    
                    if (nvml.p_nvmlDeviceGetP2PStatus) {
                        nvmlGpuP2PStatus_t p2p_status;
                        if (nvml.p_nvmlDeviceGetP2PStatus(device1, device2, NVML_P2P_CAPS_INDEX_READ, &p2p_status) == NVML_SUCCESS) {
                            // Only report NVLink if P2P is actually supported/enabled
                            if (p2p_status == NVML_P2P_STATUS_OK) {
                                nvlink_functional = true;
                            }
                        }
                    } else {
                        // If P2P API unavailable, use conservative topology-only approach
                        if (topology_level == NVML_TOPOLOGY_INTERNAL || topology_level == NVML_TOPOLOGY_SINGLE) {
                            nvlink_functional = true;
                        }
                    }
                    
                    if (nvlink_functional) {
                        is_nvlink = true;
                    }
                }
            }
        }
    }
    
    if (is_nvlink) {
        interconnect_info.link_type = "NVLink";
    } else {
        interconnect_info.link_type = "PCIe";
    }
    
    return interconnect_info;
}

/**
 * @brief Discover GPU interconnects and populate peer connection information.
 *
 * Analyzes all GPU pairs to determine interconnect types and populate
 * the peer_connections map in each GPU's topology information.
 *
 * @param gpus Reference to vector of GPU topology information to update.
 * @param nvml NVML loader instance.
 */
void discover_gpu_interconnects(std::vector<GpuTopologyInfo>& gpus, NvmlLoader& nvml) {
    if (!nvml.available() || !nvml.p_nvmlDeviceGetTopologyCommonAncestor) {
        return;
    }

    for (size_t i = 0; i < gpus.size(); ++i) {
        for (size_t j = i + 1; j < gpus.size(); ++j) {
            nvmlDevice_t device1, device2;

            if (nvml.p_nvmlDeviceGetHandleByIndex_v2(i, &device1) == NVML_SUCCESS &&
                nvml.p_nvmlDeviceGetHandleByIndex_v2(j, &device2) == NVML_SUCCESS) {
                std::optional<GpuInterconnectInfo> interconnect_info = detect_gpu_interconnect_info(device1, device2, nvml);
                if (interconnect_info.has_value()) {
                    gpus[i].peer_connections.insert({j, interconnect_info.value()});
                    gpus[j].peer_connections.insert({i, interconnect_info.value()});
                }
            }
        }
    }
}

}  // namespace

bool TopologyDiscovery::discover() {
    SystemTopologyInfo topology;
    NvmlLoader& nvml = get_nvml_loader();
    nvmlReturn_t result = NVML_SUCCESS;
    if (!nvml.available()) {
        std::cerr << "NVML not available: failed to load libnvidia-ml.so.1" << std::endl;
        // Continue anyway to report system info even without GPUs
    } else {
        result = nvml.p_nvmlInit_v2();
        if (result != NVML_SUCCESS) {
            std::cerr << "Failed to initialize NVML: " << nvml.p_nvmlErrorString(result)
                      << std::endl;
            // Continue anyway to report system info even without GPUs
        }
    }

    // Get GPU count
    unsigned int device_count = 0;
    bool nvml_available = false;
    if (nvml.available() && result == NVML_SUCCESS) {
        result = nvml.p_nvmlDeviceGetCount_v2(&device_count);
        if (result != NVML_SUCCESS) {
            std::cerr << "Warning: Failed to get device count: "
                      << nvml.p_nvmlErrorString(result) << std::endl;
            device_count = 0;
        } else {
            nvml_available = true;
        }
    }

    // Discover network devices
    std::vector<NetworkDeviceWithTopology> network_devices_with_topology =
        discover_network_devices_with_topology();

    // Get system information
    topology.hostname = get_hostname();
    topology.num_numa_nodes = count_numa_nodes();
    topology.num_gpus = device_count;
    topology.num_network_devices = static_cast<int>(network_devices_with_topology.size());
    topology.cpu_type = get_cpu_type();
    topology.num_cpu_cores = get_num_cpu_cores();

    // Convert network devices to public format
    topology.network_devices.clear();
    for (auto const& dev : network_devices_with_topology) {
        NetworkDeviceInfo info;
        info.name = dev.name;
        info.numa_node = dev.numa_node;
        info.pci_bus_id = dev.pci_bus_id;
        info.device_type = dev.device_type;
        info.is_up = dev.is_up;
        info.link_speed = dev.link_speed;
        topology.network_devices.push_back(info);
    }

    // Collect GPU information
    topology.gpus.clear();

    for (unsigned int i = 0; i < device_count; ++i) {
        nvmlDevice_t device;
        result = nvml.p_nvmlDeviceGetHandleByIndex_v2(i, &device);
        if (result != NVML_SUCCESS) {
            std::cerr << "Warning: Failed to get handle for GPU " << i << ": "
                      << nvml.p_nvmlErrorString(result) << std::endl;
            continue;
        }

        GpuTopologyInfo gpu;
        gpu.id = i;

        // Get device name, PCI bus ID and UUID
        std::array<char, NVML_DEVICE_NAME_BUFFER_SIZE> name{};
        result =
            nvml.p_nvmlDeviceGetName(device, name.data(), NVML_DEVICE_NAME_BUFFER_SIZE);
        if (result == NVML_SUCCESS) {
            gpu.name = std::string(name.data());
        } else {
            gpu.name = "Unknown";
        }

        nvmlPciInfo_t pci_info;
        result = nvml.p_nvmlDeviceGetPciInfo_v3(device, &pci_info);
        if (result == NVML_SUCCESS) {
            gpu.pci_bus_id = std::string(pci_info.busId);
        } else {
            std::cerr << "Warning: Failed to get PCI info for GPU " << i << std::endl;
            continue;
        }

        std::array<char, NVML_DEVICE_UUID_BUFFER_SIZE> uuid{};
        result =
            nvml.p_nvmlDeviceGetUUID(device, uuid.data(), NVML_DEVICE_UUID_BUFFER_SIZE);
        if (result == NVML_SUCCESS) {
            gpu.uuid = std::string(uuid.data());
        } else {
            gpu.uuid = "Unknown";
        }

        // Get NUMA node and CPU affinity from /sys
        gpu.numa_node = get_numa_node_from_sys(gpu.pci_bus_id);
        gpu.cpu_affinity_list = get_cpu_affinity_from_sys(gpu.pci_bus_id);
        gpu.cpu_cores = parse_cpu_list(gpu.cpu_affinity_list);

        // Memory binding is typically the same as NUMA node
        if (gpu.numa_node >= 0) {
            gpu.memory_binding.push_back(gpu.numa_node);
        }

        // Map network devices to this GPU using PCIe topology
        gpu.network_devices = map_network_devices_to_gpu(
            gpu.pci_bus_id, gpu.numa_node, topology.network_devices
        );

        topology.gpus.push_back(gpu);
    }
    
    // Discover GPU interconnects
    if (nvml_available) {
        discover_gpu_interconnects(topology.gpus, nvml);
        nvml.p_nvmlShutdown();
    }

    topology_ = std::move(topology);
    return true;
}

}  // namespace rapidsmpf
