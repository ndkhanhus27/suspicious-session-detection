"""Shared schema for suspicious-session training and inference."""

SENSOR_NAMES = ("accel", "baro", "grav", "gyro", "light", "mag", "prox", "rot")
PERMISSION_NAMES = (
    "accounts", "camera", "contacts", "loc.coarse", "loc.fine",
    "net.state", "phone.state", "sms", "storage.read", "wifi.state",
)
NUMERIC_COLUMNS = (
    "handshake_ms", "retry_count", "sensor_consistency", "session_duration_s",
    "scan_duration_ms", "visible_network_count", "battery_level",
    "storage_free_ratio", "ram_used_ratio", "process_count", "step_ratio",
    "hour_of_day", "noise_a", "noise_b", "noise_c",
)
CATEGORICAL_COLUMNS = ("connection_type", "os_family", "app_build_channel")
EXPECTED_MISSING_COLUMNS = frozenset({"battery_level", "sensor_consistency"})
RATIO_COLUMNS = frozenset({
    "sensor_consistency", "battery_level", "storage_free_ratio", "ram_used_ratio",
})
COUNT_COLUMNS = frozenset({"retry_count", "visible_network_count", "process_count"})
NONNEGATIVE_COLUMNS = COUNT_COLUMNS | {
    "handshake_ms", "session_duration_s", "scan_duration_ms", "step_ratio",
}
