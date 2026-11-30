J=/root/spatialforge-rebuild/jobs/86bc00af296d45dea88d35119a15d47f
echo '== full texture.log (the 343s stage), CR-normalised'
tr '\r' '\n' < "$J/mvs/texture.log" | grep -vE '^\s*$' | sed 's/^/  /'
echo
echo '== and the refine log phases for reference'
tr '\r' '\n' < "$J/mvs/refine.log" | grep -oE '[A-Z][^.]*(completed|initialized)[^(]*\([0-9][^)]*\)' | sed 's/^/  /'
