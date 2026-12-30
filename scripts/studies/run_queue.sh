# usage: run_queue.sh jobsfile prefix parallel
jobs=$1; pre=$2; P=${3:-4}
i=0; : > /tmp/q_$pre.txt
while IFS= read -r line; do i=$((i+1)); printf '%s\t%s\n' "$i" "$line" >> /tmp/q_$pre.txt; done < "$jobs"
cut -f1 /tmp/q_$pre.txt | xargs -P $P -I{} bash -c "line=\$(awk -F'\t' -v n={} '\$1==n{print \$2}' /tmp/q_$pre.txt); bash -c \"\$line\" > runs/logs/${pre}_job{}.log 2>&1"
