#!/usr/bin/env bash
# Reads one run's job log on stdin and prints what its STAGE lines (helpers/stages.py) say,
# for run_job.sh to open the Healthchecks ping with:
#
#   failed: <stage> (<error>); ...
#   skipped: <stage> (<reason>); ...
#   unfinished: <stage>          started, never ended: the job was killed or died in it
#   notes: <text>; <text>; and <n> more      the run's NOTE lines (helpers/stages.py note)
#   slowest: <stage> <secs>s, ...
#
# A line it has nothing for is left out. tqdm redraws its bar with carriage returns, so a
# STAGE or NOTE line can follow a bar frame on one log line: the line is read from its tag on.
# Plain POSIX awk: prod's mawk has no asort.

SLOWEST=5  # enough to show where a long run went without burying the failures above
NOTES=3    # a count of failed captures is one note; meditate's ship-gate table is one per row

tr '\r' '\n' | awk -v slowest="$SLOWEST" -v notes="$NOTES" '
{
    at = index($0, "STAGE\t")
    if (!at) {
        at = index($0, "NOTE\t")
        text = substr($0, at + 5)
        if (at && text != "" && ++noted <= notes) note = (note == "" ? "" : note "; ") text
        next
    }
    split(substr($0, at), f, "\t")
    status = f[2]; name = f[3]; secs = f[4]; detail = f[5]
    if (status == "start") { open[name] = ++opened; next }
    delete open[name]
    if (status == "fail") failed = (failed == "" ? "" : failed "; ") name " (" detail ")"
    if (status == "skip") skipped = (skipped == "" ? "" : skipped "; ") name " (" detail ")"
    if (status == "ok" || status == "fail") { timed++; tname[timed] = name; tsecs[timed] = secs + 0 }
}
END {
    if (failed != "") print "failed: " failed
    if (skipped != "") print "skipped: " skipped
    for (name in open) order[open[name]] = name
    for (k = 1; k <= opened; k++) if (k in order) unfinished = (unfinished == "" ? "" : unfinished ", ") order[k]
    if (unfinished != "") print "unfinished: " unfinished
    if (noted > notes) note = note "; and " (noted - notes) " more"
    if (note != "") print "notes: " note
    for (k = 1; k <= slowest && k <= timed; k++) {
        best = 0
        for (j = 1; j <= timed; j++)
            if (!(j in taken) && (best == 0 || tsecs[j] > tsecs[best])) best = j
        taken[best] = 1
        slow = (k == 1 ? "" : slow ", ") tname[best] " " tsecs[best] "s"
    }
    if (slow != "") print "slowest: " slow
}'
