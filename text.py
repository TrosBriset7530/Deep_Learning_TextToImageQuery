import pandas as pd
import re;import time
f = open("response_blip (3).txt")
data = [['image_name'],['caption']]
text = []
for i in (f):
    text.append(i)
    if len(text) == 7:
        for line in text:
            if 'image' in line:
                image_name = line.split(':')[0].strip()
                data[0].append(image_name)
                print(image_name)
            else:
                data[1].append(line.strip())
                print(line.strip())
        text.clear()
        print(data[1][0],data[1][1],data[1][2],data[1][3],data[1][4],data[1][5])
        time.sleep(2)  
df = pd.DataFrame(data, columns=['image_name', 'caption'])
df.to_csv('output.csv', index=False)

print(df.head())
