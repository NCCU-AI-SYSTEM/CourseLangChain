#!/usr/bin/env bash
# Scan the files git tracks in this repo (not the submodules) for things that must not
# be published: public IPv4 addresses, email addresses other than placeholders, private
# keys, and the extra strings listed in HOST_DENYLIST (one per line; kept in a CI secret
# and in your shell, never in the repo, because the list itself is what we hide).
#
#   bash scripts/check-public.sh              # tracked files in the working tree
#   bash scripts/check-public.sh --history    # every commit reachable from HEAD
# Exit code 1 when something is found. Run it before every push.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 2
# outside a git checkout (e.g. an exported tree) nothing would be scanned: say so, do not pass
git rev-parse --is-inside-work-tree >/dev/null 2>&1 || { echo "check-public: not a git checkout" >&2; exit 2; }

# IPv4 that may appear: loopback (incl. docker's resolver 127.0.0.11), unspecified, and the
# documentation ranges. Private ranges are reported too: a host LAN or docker subnet in a
# public repo says something about the deployment. Add an address here only on purpose.
ALLOWED_IP='^(127\.|0\.0\.0\.0$|192\.0\.2\.|198\.51\.100\.|203\.0\.113\.)'
# One octet: 0-255 without leading zeros (SVG coordinates such as 001.02.003.022 are not addresses).
OCTET='(25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])'
# Placeholder addresses: reserved example domains and the .invalid / .test top-level domains,
# GitHub's noreply addresses, and one made-up address used by old tests.
ALLOWED_EMAIL='@((.+\.)?example(\.(com|net|org|edu)(\.tw)?)?|(.+\.)?(invalid|test)|users\.noreply\.github\.com)$|^a@b\.com$'
# Four-part package and browser versions look like addresses. Only these spellings are removed
# before matching, so another address on the same line is still reported.
QUAD='[0-9]+(\.[0-9]+){3}'

content() {
  if [[ "${1:-}" == "--history" ]]; then
    git log -p --all --format='commit %H' -- . ':(exclude)CourseLangChain' ':(exclude)CourseLangChain-frontend'
  else
    git ls-files -z -- . ':(exclude)CourseLangChain' ':(exclude)CourseLangChain-frontend' |
      xargs -0 grep -IHn '' 2>/dev/null
  fi
}

found=0
report() { printf 'check-public: %s\n' "$1" >&2; found=1; }

text="$(content "${1:-}")"
# What the address checks read (HOST_DENYLIST and the key checks read $text as it is):
# without the +/- column of a diff, which would turn a decorator into an email address,
# and without version numbers (lock files, wheel names, conda lists, user-agent strings).
generic="$(sed -E \
  -e 's/^[+-]//' \
  -e "s/version = \"$QUAD\"/version/g" \
  -e "s/-$QUAD-(py|cp)/-\2/g" \
  -e "s/(- lib[a-z0-9-]+)=$QUAD/\1/g" \
  -e "s#(Chrome|Chromium|Safari|Firefox|Edg)/$QUAD#\1#g" <<<"$text")"

while IFS= read -r ip; do
  [[ -z "$ip" || "$ip" =~ $ALLOWED_IP ]] && continue
  report "public IPv4 address: $ip"
done < <(grep -oE "(^|[^0-9.])$OCTET(\\.$OCTET){3}([^0-9.]|\$)" <<<"$generic" | grep -oE "$OCTET(\\.$OCTET){3}" | sort -u)

while IFS= read -r mail; do
  [[ -z "$mail" || "$mail" =~ $ALLOWED_EMAIL ]] && continue
  report "email address: $mail"
done < <(grep -oiE '\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b' <<<"$generic" | sort -u)

grep -qE 'BEGIN [A-Z ]*PRIVATE KEY' <<<"$text" && report "private key block"
grep -qE 'ssh-(ed25519|rsa) AAAA[0-9A-Za-z+/]{20,}' <<<"$text" && report "ssh public key"
grep -qE 'SHA256:[0-9A-Za-z+/]{43}' <<<"$text" && report "ssh host key fingerprint"

if [[ -n "${HOST_DENYLIST:-}" ]]; then
  while IFS= read -r word; do
    [[ -z "$word" ]] && continue
    grep -qiF -- "$word" <<<"$text" && report "a string from HOST_DENYLIST (not printed)"
  done <<<"$HOST_DENYLIST"
else
  printf 'check-public: HOST_DENYLIST is not set; only the generic checks ran\n' >&2
fi

[[ $found == 0 ]] && printf 'check-public: clean\n' >&2
exit "$found"
