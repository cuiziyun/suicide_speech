#!bin/bash
task_list="00 03 04 05 06 07 08 09 10"
for task in $task_list
do
    input_wav="audio/${task}/*"
    output_dir="audio-fast/${task}/"
    mkdir -p $output_dir
    for file in $input_wav
    do
        file_name="${file:44}"
        echo "$file_name"
        output_wav="${output_dir}${file_name}"
        sox $file $output_wav tempo 1.1
        # length=${#file}
        # echo "$file $length ${#input_wav}"
    done
done