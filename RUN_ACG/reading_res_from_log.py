import os
import re
ABS_PATH = os.path.dirname(os.path.abspath(__file__))
RES_LOG_PATH = os.path.join(ABS_PATH, 'res_log')

if __name__ == '__main__':
    file_list = os.listdir(RES_LOG_PATH)
    for each_file in file_list:
        model_name = each_file.split('.')[0]
        with open(os.path.join(RES_LOG_PATH, each_file), 'r') as f:
            file_content = f.read()
        match_pattern = re.compile(r'\[ASR\]:\s*([0-9]*)/([0-9]*)', re.DOTALL)

        all_match = match_pattern.findall(file_content)
        asr_count = 0
        total_count = 0
        for each_match in all_match:
            asr_count += int(each_match[0])
            total_count += int(each_match[1])
        print(f'{model_name}: {asr_count}/{total_count}, acc: {asr_count/total_count*100:.2f}')
        a = 1
        # match_pattern = [ASR]: 51/100