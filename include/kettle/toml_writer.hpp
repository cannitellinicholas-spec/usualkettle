#pragma once

#include "kettle/hardware.hpp"
#include "kettle/trueline.hpp"

#include <string>

namespace kettle {

std::string render_kettle_toml(const HardwareProfile& hw,
                               const TrueLineReport& tl,
                               const std::string& preset_name = "",
                               double thermal_abort_c = 82.0);

std::string render_trueline_summary(const HardwareProfile& hw,
                                    const TrueLineReport& tl);

} // namespace kettle
