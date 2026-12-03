#!/usr/bin/env bash
# Shared-use guard for the Orin (read-only): exit 0 when no other user's experiment is running, 1 otherwise.
# Run before any live action: power, driver enable, control-rights switch, or motion.

# Directories under /home/astribot that belong to the vendor or the desktop, not to a person.
# Desktop, Documents (the SDK and its examples) and Downloads count as someone's.
NOT_PERSONAL="activemoma|workspace|camera_parameter|release_ota|factory_change_env_script|Log|logs|Music|Pictures|Public|Templates|Videos|snap|tmp|audio_dataset|CH341SER_LINUX|jps"

busy=0
# Python interpreters by their executable: a script started through its #! line or an entry point is not named python
#, while a tmux server or a shell that only mentions python in its command line is not one (the shared
# tmux server kept a colleague's command line for as long as any session lived).
for pid in $(pgrep -u astribot -f python); do
  exe=$(readlink "/proc/$pid/exe" 2>/dev/null) || continue
  case "${exe##*/}" in python*) ;; *) continue ;; esac
  args=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null) || continue
  cwd=$(readlink "/proc/$pid/cwd" 2>/dev/null)
  owner_dir=$(printf '%s\n%s\n' "$args" "$cwd" | grep -o -E '/home/astribot/[^/ ]+' | sed 's|/home/astribot/||' \
    | grep -v -E "^(\..*|$NOT_PERSONAL)$" | head -1)
  [ -n "$owner_dir" ] || continue
  seconds=$(ps -o etimes= -p "$pid" 2>/dev/null | tr -d ' ')  # empty if it has just exited
  [ -n "$seconds" ] || continue
  printf 'busy: pid %s in %s, running %d min: %s\n' "$pid" "$owner_dir" "$(( seconds / 60 ))" "$(echo "$args" | cut -c1-150)"
  busy=1
done
echo "sessions:"
who | sed 's/^/  /'
[ "$busy" -eq 0 ] && echo "robot free: no other experiment is running"
exit "$busy"
