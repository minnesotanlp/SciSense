# vLLM Benchmark Results

For both cases below, each prompt in `concurrent_vllm.py` is executed once in sequence.  
The recorded values represent the **time to completion** for each run.

---

## Single Node — 10 Sequential Outputs

| Run | Input Tokens | Output Tokens | Time (s) |
|-----|--------------|---------------|----------|
| 1   | 79           | 744           | 11.128   |
| 2   | 70           | 778           | 11.550   |
| 3   | 68           | 1989          | 29.854   |
| 4   | 83           | 1326          | 19.611   |
| 5   | 68           | 1166          | 17.183   |
| 6   | 76           | 1006          | 14.845   |
| 7   | 357          | 2326          | 34.740   |
| 8   | 274          | 3806          | 57.331   |
| 9   | 82           | 1248          | 18.446   |
| 10  | 87           | 1614          | 24.047   |

---

## Router — 10 Sequential Outputs

| Run | Input Tokens | Output Tokens | Time (s) |
|-----|--------------|---------------|----------|
| 1   | 78           | 788           | 11.694   |
| 2   | 72           | 671           | 9.931    |
| 3   | 69           | 1731          | 25.922   |
| 4   | 80           | 1317          | 19.721   |
| 5   | 65           | 1196          | 17.737   |
| 6   | 76           | 1003          | 14.887   |
| 7   | 357          | 2740          | 41.037   |
| 8   | 274          | 3717          | 55.797   |
| 9   | 82           | 1285          | 18.960   |
| 10  | 87           | 1685          | 25.144   |

---

## Throughput Metrics

All results below follow the format:

time,total_in,total_out,total_tokens,avg_in_tps,avg_out_tps,avg_total_tps

---

# Single Node (vLLM) Benchmark

| Concurrency | Time (s) | In | Out | Total | Avg In TPS | Avg Out TPS | Avg Total TPS |
|-------------|----------|----|-----|-------|------------|-------------|---------------|
| 1           | 14.005   | 76 | 936 | 1012  | 5.43       | 66.83       | 72.26         |
| 4           | 38.061   | 283| 4081| 4364  | 7.44       | 107.22      | 114.66        |
| 16          | 61.874   |1146|17458|18604  |18.52       |282.15       |300.68         |
| 64          | 99.288   |4568|76146|80714  |46.01       |766.92       |812.93         |
| 256         |154.372   |18349|316813|335162|118.86      |2052.27      |2171.14        |
| 1024        |532.800   |72099|1413108|1485207|135.32    |2652.23      |2787.55        |
| 2048        |1028.461  |143860|2893972|3037832|139.88   |2813.88      |2953.76        |
| 4096        |2024.648  |287295|5854371|6141666|141.90   |2891.55      |3033.45        |

---

# Multi Node — Router ×1

| Concurrency | Time (s) | In | Out | Total | Avg In TPS | Avg Out TPS | Avg Total TPS |
|-------------|----------|----|-----|-------|------------|-------------|---------------|
| 1           |10.722|72|702|774|6.72|65.47|72.19|
| 4           |36.261|295|3936|4231|8.14|108.55|116.68|
| 16          |64.537|1149|18065|19214|17.80|279.92|297.72|
| 64          |100.320|4575|77811|82386|45.60|775.63|821.23|
| 256         |157.407|18341|312351|330692|116.52|1984.36|2100.88|
| 1024        |527.838|71987|1410166|1482153|136.38|2671.59|2807.97|
| 2048        |1032.309|143883|2901430|3045313|139.38|2810.62|2950.00|

---

# Multi Node — Router ×2

| Concurrency | Time (s) | In | Out | Total | Avg In TPS | Avg Out TPS | Avg Total TPS |
|-------------|----------|----|-----|-------|------------|-------------|---------------|
| 2           |11.994|142|1579|1721|11.84|131.65|143.49|
| 8           |41.977|556|9257|9813|13.25|220.53|233.77|
| 32          |67.019|2296|38152|40448|34.26|569.27|603.53|
| 128         |99.587|9170|155623|164793|92.08|1562.68|1654.76|
| 512         |156.961|36658|623340|659998|233.55|3971.31|4204.86|
| 2048        |529.578|144083|2831701|2975784|272.07|5347.09|5619.16|
| 4096        |1028.677|287609|5801721|6089330|279.59|5639.98|5919.57|

---

# Multi Node — Router ×4

| Concurrency | Time (s) | In | Out | Total | Avg In TPS | Avg Out TPS | Avg Total TPS |
|-------------|----------|----|-----|-------|------------|-------------|---------------|
| 4           |26.459|286|5020|5306|10.81|189.73|200.54|
| 16          |40.707|1125|18274|19399|27.64|448.91|476.55|
| 64          |66.778|4586|76258|80844|68.68|1141.96|1210.64|
| 256         |101.301|18298|308130|326428|180.63|3041.71|3222.34|
| 1024        |156.704|73419|1235554|1308973|468.52|7884.62|8353.14|
| 8192        |1022.495|569740|11462233|12031973|557.21|11210.07|11767.27|

---

# Multi Node — Router ×7

| Concurrency | Config | Time (s) | In | Out | Total | Avg In TPS | Avg Out TPS | Avg Total TPS |
|-------------|--------|----------|----|-----|-------|------------|-------------|---------------|
| 7           | 1×7    |29.310|501|7285|7786|17.09|248.55|265.64|
| 28          | 4×7    |42.949|2007|32258|34265|46.73|751.08|797.82|
| 112         |16×7    |70.475|8017|135439|143456|113.76|1921.81|2035.57|
| 448         |64×7    |100.233|32111|542511|574622|320.36|5412.51|5732.88|
| 1792        |256×7   |157.981|128281|2169366|2297647|812.00|13731.83|14543.83|
| 3584        |512×7   |286.428|253342|4742921|4996263|884.49|16558.86|17443.35|
| 7168       |1024×7   | 535.253|504811|9905706|10410517|943.13|18506.60|19449.72
| 14336 (!SYN Errors)       |2048×7  |1017.380|991670|19915247|20906917|974.73|19575.02|20549.75|


Excellent. The major bug fixes appear to have been implemented. I will now work with you to debug this in the following steps: 
  (1) I want to first verify that the pipeline will output things that are approximately correct. To do so I will generate only  
  8 total research plans (corresponding to 4 paper ids) with a concurrency of 4. From this, I will then inspect the (a)          
  obsidian files, (b) network files, (c) research plans, (d) client logs, and (e) server side logs from the router.\n (2) After  
  completing (1) and verifying that everything works as intended, I will increase the parallelism to a higher level (up to 1792) 
  and get the time spent inside of the each of the sections based off of the client logging. From these we will (a) ensure that  
  the throughput of our client is approximately close to that of the 7x Mulit-Node server (currently running on our machines) -  
  iterating on the async llm client as needed ... and (b) we will handle any client side bottlenecks by making use of some       
  caches, given that the likely error would be memory loading.\n (3) Then we will use a larger configuration of the threads for  
  maximum throughput with our optimized setup in order to generate a total of 25k research plans (12.5k for each paper id). (A)  
  Additionally, at each stage, we will debug more significant errors as they arise from examining the logs. With that, let's get 
  started with (1) - you handle the first implementation and I will run afterwards, extracting and examining the necessary       
  files. We will then either iterate or move on to the next step based on these results. 