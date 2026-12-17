"""Wire markers used on the right follower's existing ROS command route."""
PROBE_PREFIX = "student_probe_"
COMMAND_PREFIX = "student_command_"
JS_PROBE_PREFIX = "student_js_probe_"
JS_PREFIX = "student_homing_js_"
MIT_HOLD_PREFIX = "student_homing_mit_"
RECEIPT_TOPIC = "student_command_receipt"
# Subprefixes retain the mux ownership, freshness and no-cache checks.
TIMED_JS_PREFIX = JS_PREFIX + "spatial_"
TIMED_HOLD_PREFIX = MIT_HOLD_PREFIX + "spatial_"
# Direct IK requests still take the mux's owned, fresh, non-cached MIT route.
DIRECT_MIT_PREFIX = MIT_HOLD_PREFIX + "direct_"
TIMED_PROBE_PREFIX = JS_PREFIX + "probe_spatial_"
TIMED_ARM_GAP = .060  # one 50 Hz interval at 3 rad/s
TIMED_WIDTH_GAP = .008  # allow measured jaw lag against the loaded cube
