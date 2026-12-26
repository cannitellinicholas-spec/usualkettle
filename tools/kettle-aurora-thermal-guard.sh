#!/usr/bin/env bash
# UsualKettle Fan-Safety & Thermal Abort Watchdog for cometlake-ddr4 (Alienware Aurora R11 0N43JM)
# Rules:
#   - pwm2_enable=1, pwm2=255 (Top AIO radiator exhaust fan @ 100% while active)
#   - pwm3_enable=2 ALWAYS (Front intake under Dell BIOS auto — NEVER write pwm3=255!)
#   - Corsair AIO pump (fan1_input: nominal 4261-4295 RPM) stall abort < 2500 RPM
#   - Hard abort kettle-serve.service at Package/Core temp >= 78.0 C (78000 mC)
#   - NEVER touch Intel RAPL power limits (/sys/class/powercap/intel-rapl*)
#   - Cleanly restore pwm2_enable=2 & pwm3_enable=2 on exit once cooled <= 55 C

set -euo pipefail

ABORT_MILLIC="${KETTLE_THERMAL_ABORT_MC:-78000}"     # 78.0 C hard abort
COOLDOWN_MILLIC="${KETTLE_COOLDOWN_MC:-55000}"       # 55.0 C safe restore threshold
PUMP_MIN_RPM="${KETTLE_PUMP_MIN_RPM:-2500}"          # Nominal 4261-4295 RPM
POLL_SEC="${KETTLE_POLL_SEC:-1.5}"
SIDECAR_UNIT="${KETTLE_SIDECAR_UNIT:-kettle-serve.service}"
LOCKOUT_FILE="/run/kettle/thermal_lockout"

mkdir -p /run/kettle

find_hwmon_by_name() {
    local target="$1" d
    for d in /sys/class/hwmon/hwmon*; do
        [[ -f "$d/name" ]] || continue
        if [[ "$(<"$d/name")" == "$target" ]]; then
            printf '%s\n' "$d"
            return 0
        fi
    done
    return 1
}

DELL_HWMON="$(find_hwmon_by_name dell_smm || true)"
if [[ -z "$DELL_HWMON" ]]; then
    modprobe dell-smm-hwmon 2>/dev/null || true
    sleep 0.5
    DELL_HWMON="$(find_hwmon_by_name dell_smm || true)"
fi
CORETEMP_HWMON="$(find_hwmon_by_name coretemp || true)"

if [[ -z "$DELL_HWMON" || -z "$CORETEMP_HWMON" ]]; then
    logger -t kettle-thermal -p daemon.err "FATAL: dell_smm ($DELL_HWMON) or coretemp ($CORETEMP_HWMON) missing!"
    exit 1
fi

read_max_cpu_millic() {
    local max_t=0 val f
    for f in "$CORETEMP_HWMON"/temp*_input; do
        [[ -r "$f" ]] || continue
        val="$(<"$f")"
        (( val > max_t )) && max_t="$val"
    done
    printf '%d\n' "$max_t"
}

write_if_changed() {
    local path="$1" want="$2" cur=""
    [[ -w "$path" ]] || return 0
    [[ -r "$path" ]] && cur="$(<"$path" 2>/dev/null || true)"
    if [[ "$cur" != "$want" ]]; then
        printf '%s' "$want" > "$path"
    fi
}

enforce_active_cooling() {
    # NEVER set pwm3=255; enforce BIOS auto (2) on pwm3_enable
    if [[ -e "$DELL_HWMON/pwm3_enable" ]]; then
        write_if_changed "$DELL_HWMON/pwm3_enable" "2"
    fi
    # Lock AIO radiator fan pwm2 to manual (1) @ 255, writing only on SMM drift to minimize SMIs
    write_if_changed "$DELL_HWMON/pwm2_enable" "1"
    write_if_changed "$DELL_HWMON/pwm2" "255"
}

restore_bios_auto() {
    local t_now
    t_now="$(read_max_cpu_millic)"
    # If stopping after a hot load/abort, hold pwm2=255 briefly until silicon <= 55 C (max 45s)
    local waited=0
    while (( t_now > COOLDOWN_MILLIC && waited < 30 )); do
        write_if_changed "$DELL_HWMON/pwm2_enable" "1"
        write_if_changed "$DELL_HWMON/pwm2" "255"
        sleep 1.5
        t_now="$(read_max_cpu_millic)"
        (( waited += 1 ))
    done
    [[ -w "$DELL_HWMON/pwm3_enable" ]] && printf '2' > "$DELL_HWMON/pwm3_enable" || true
    [[ -w "$DELL_HWMON/pwm2_enable" ]] && printf '2' > "$DELL_HWMON/pwm2_enable" || true
    logger -t kettle-thermal -p daemon.notice "Restored Dell BIOS auto fan control (pwm2_enable=2, pwm3_enable=2) at $((t_now/1000))C."
}

trap restore_bios_auto EXIT INT TERM

rm -f "$LOCKOUT_FILE"
enforce_active_cooling
logger -t kettle-thermal -p daemon.info "Started Aurora R11 guard: dell_smm=$DELL_HWMON coretemp=$CORETEMP_HWMON pwm2=255 pwm3_enable=2 abort=$((ABORT_MILLIC/1000))C"

while true; do
    enforce_active_cooling

    t_mc="$(read_max_cpu_millic)"
    pump_rpm=4280
    if [[ -r "$DELL_HWMON/fan1_input" ]]; then
        pump_rpm="$(<"$DELL_HWMON/fan1_input" 2>/dev/null || echo 4280)"
    fi

    if (( t_mc >= ABORT_MILLIC )) || (( pump_rpm > 0 && pump_rpm < PUMP_MIN_RPM )); then
        reason="TEMP=${t_mc}mC (limit ${ABORT_MILLIC}mC) PUMP=${pump_rpm}RPM (min ${PUMP_MIN_RPM}RPM)"
        printf '%s %s\n' "$(date -Is)" "$reason" > "$LOCKOUT_FILE"
        logger -t kettle-thermal -p daemon.crit "THERMAL/PUMP ABORT TRIGGERED ($reason)! Stopping $SIDECAR_UNIT immediately; holding pwm2=255!"
        systemctl stop "$SIDECAR_UNIT" || pkill -TERM -f "kettle-serve" || true
    fi

    sleep "$POLL_SEC"
done
