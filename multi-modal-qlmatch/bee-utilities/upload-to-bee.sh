#!/bin/bash
# Upload a BEE zip to the BNL Bee server and print the set URL (fm4npp-lartpc #17).
# Same as wcp-porting-validation/upload-to-bee.sh (Django csrftoken, then POST /upload/), with the cookie file in a temp dir.
# Usage: upload-to-bee.sh FILE.zip
set -e
LOGIN_URL=https://www.phy.bnl.gov/twister/bee
TMP=$(mktemp -d); COOKIES=$TMP/cookies.txt; trap 'rm -rf "$TMP"' EXIT
CURL_BIN="curl -k -s -c $COOKIES -b $COOKIES -e $LOGIN_URL"
$CURL_BIN $LOGIN_URL > /dev/null
DJANGO_TOKEN="$(grep csrftoken $COOKIES | sed 's/^.*csrftoken\s*//')"
[ -n "$DJANGO_TOKEN" ] || { echo "no csrftoken from $LOGIN_URL" >&2; exit 1; }
UUID="$($CURL_BIN -H "X-CSRFToken: $DJANGO_TOKEN" -F "file=@$1" $LOGIN_URL/upload/)"
[[ "$UUID" =~ ^[0-9a-f-]{36}$ ]] || { echo "upload failed: $UUID" >&2; exit 1; }
echo "$LOGIN_URL/set/$UUID/event/list/"
