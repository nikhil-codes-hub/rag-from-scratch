#!/bin/bash
# Download 83 missing papers for evaluation
# Uses curl -k to bypass VPN SSL inspection
echo "Downloading 83 papers into data/papers/..."
cd data/papers

curl -s -k -L -o 1312.6114v11.pdf https://arxiv.org/pdf/1312.6114v11 && echo "[1/83] 1312.6114v11" &
curl -s -k -L -o 1406.2661v1.pdf https://arxiv.org/pdf/1406.2661v1 && echo "[2/83] 1406.2661v1" &
curl -s -k -L -o 1412.6980v9.pdf https://arxiv.org/pdf/1412.6980v9 && echo "[3/83] 1412.6980v9" &
curl -s -k -L -o 1503.02531v1.pdf https://arxiv.org/pdf/1503.02531v1 && echo "[4/83] 1503.02531v1" &
curl -s -k -L -o 1508.07909v5.pdf https://arxiv.org/pdf/1508.07909v5 && echo "[5/83] 1508.07909v5" &
wait
sleep 2

curl -s -k -L -o 1606.08415v5.pdf https://arxiv.org/pdf/1606.08415v5 && echo "[6/83] 1606.08415v5" &
curl -s -k -L -o 1607.06450v1.pdf https://arxiv.org/pdf/1607.06450v1 && echo "[7/83] 1607.06450v1" &
curl -s -k -L -o 1702.08734v1.pdf https://arxiv.org/pdf/1702.08734v1 && echo "[8/83] 1702.08734v1" &
curl -s -k -L -o 1710.10903v3.pdf https://arxiv.org/pdf/1710.10903v3 && echo "[9/83] 1710.10903v3" &
curl -s -k -L -o 1804.07461v3.pdf https://arxiv.org/pdf/1804.07461v3 && echo "[10/83] 1804.07461v3" &
wait
sleep 2

curl -s -k -L -o 1808.06226v1.pdf https://arxiv.org/pdf/1808.06226v1 && echo "[11/83] 1808.06226v1" &
curl -s -k -L -o 1810.04805v2.pdf https://arxiv.org/pdf/1810.04805v2 && echo "[12/83] 1810.04805v2" &
curl -s -k -L -o 1901.02860v3.pdf https://arxiv.org/pdf/1901.02860v3 && echo "[13/83] 1901.02860v3" &
curl -s -k -L -o 1901.04085v1.pdf https://arxiv.org/pdf/1901.04085v1 && echo "[14/83] 1901.04085v1" &
curl -s -k -L -o 1902.10909v1.pdf https://arxiv.org/pdf/1902.10909v1 && echo "[15/83] 1902.10909v1" &
wait
sleep 2

curl -s -k -L -o 1904.09751v1.pdf https://arxiv.org/pdf/1904.09751v1 && echo "[16/83] 1904.09751v1" &
curl -s -k -L -o 1904.10509v1.pdf https://arxiv.org/pdf/1904.10509v1 && echo "[17/83] 1904.10509v1" &
curl -s -k -L -o 1906.04341v1.pdf https://arxiv.org/pdf/1906.04341v1 && echo "[18/83] 1906.04341v1" &
curl -s -k -L -o 1906.08237v2.pdf https://arxiv.org/pdf/1906.08237v2 && echo "[19/83] 1906.08237v2" &
curl -s -k -L -o 1907.11692v1.pdf https://arxiv.org/pdf/1907.11692v1 && echo "[20/83] 1907.11692v1" &
wait
sleep 2

curl -s -k -L -o 1908.10084v1.pdf https://arxiv.org/pdf/1908.10084v1 && echo "[21/83] 1908.10084v1" &
curl -s -k -L -o 1910.07467v1.pdf https://arxiv.org/pdf/1910.07467v1 && echo "[22/83] 1910.07467v1" &
curl -s -k -L -o 1910.10683v4.pdf https://arxiv.org/pdf/1910.10683v4 && echo "[23/83] 1910.10683v4" &
curl -s -k -L -o 1910.13461v1.pdf https://arxiv.org/pdf/1910.13461v1 && echo "[24/83] 1910.13461v1" &
curl -s -k -L -o 2001.04451v2.pdf https://arxiv.org/pdf/2001.04451v2 && echo "[25/83] 2001.04451v2" &
wait
sleep 2

curl -s -k -L -o 2001.08361v1.pdf https://arxiv.org/pdf/2001.08361v1 && echo "[26/83] 2001.08361v1" &
curl -s -k -L -o 2002.04745v1.pdf https://arxiv.org/pdf/2002.04745v1 && echo "[27/83] 2002.04745v1" &
curl -s -k -L -o 2002.05202v1.pdf https://arxiv.org/pdf/2002.05202v1 && echo "[28/83] 2002.05202v1" &
curl -s -k -L -o 2002.05709v3.pdf https://arxiv.org/pdf/2002.05709v3 && echo "[29/83] 2002.05709v3" &
curl -s -k -L -o 2003.10555v1.pdf https://arxiv.org/pdf/2003.10555v1 && echo "[30/83] 2003.10555v1" &
wait
sleep 2

curl -s -k -L -o 2004.04906v2.pdf https://arxiv.org/pdf/2004.04906v2 && echo "[31/83] 2004.04906v2" &
curl -s -k -L -o 2004.05150v2.pdf https://arxiv.org/pdf/2004.05150v2 && echo "[32/83] 2004.05150v2" &
curl -s -k -L -o 2004.12832v2.pdf https://arxiv.org/pdf/2004.12832v2 && echo "[33/83] 2004.12832v2" &
curl -s -k -L -o 2005.11401v4.pdf https://arxiv.org/pdf/2005.11401v4 && echo "[34/83] 2005.11401v4" &
curl -s -k -L -o 2005.14165v4.pdf https://arxiv.org/pdf/2005.14165v4 && echo "[35/83] 2005.14165v4" &
wait
sleep 2

curl -s -k -L -o 2006.11239v2.pdf https://arxiv.org/pdf/2006.11239v2 && echo "[36/83] 2006.11239v2" &
curl -s -k -L -o 2009.03300v3.pdf https://arxiv.org/pdf/2009.03300v3 && echo "[37/83] 2009.03300v3" &
curl -s -k -L -o 2010.11929v2.pdf https://arxiv.org/pdf/2010.11929v2 && echo "[38/83] 2010.11929v2" &
curl -s -k -L -o 2012.14913v2.pdf https://arxiv.org/pdf/2012.14913v2 && echo "[39/83] 2012.14913v2" &
curl -s -k -L -o 2101.00190v1.pdf https://arxiv.org/pdf/2101.00190v1 && echo "[40/83] 2101.00190v1" &
wait
sleep 2

curl -s -k -L -o 2101.03961v3.pdf https://arxiv.org/pdf/2101.03961v3 && echo "[41/83] 2101.03961v3" &
curl -s -k -L -o 2102.12092v1.pdf https://arxiv.org/pdf/2102.12092v1 && echo "[42/83] 2102.12092v1" &
curl -s -k -L -o 2103.00020v1.pdf https://arxiv.org/pdf/2103.00020v1 && echo "[43/83] 2103.00020v1" &
curl -s -k -L -o 2104.09864v5.pdf https://arxiv.org/pdf/2104.09864v5 && echo "[44/83] 2104.09864v5" &
curl -s -k -L -o 2106.09685v2.pdf https://arxiv.org/pdf/2106.09685v2 && echo "[45/83] 2106.09685v2" &
wait
sleep 2

curl -s -k -L -o 2107.03374v2.pdf https://arxiv.org/pdf/2107.03374v2 && echo "[46/83] 2107.03374v2" &
curl -s -k -L -o 2108.12409v2.pdf https://arxiv.org/pdf/2108.12409v2 && echo "[47/83] 2108.12409v2" &
curl -s -k -L -o 2109.01652v5.pdf https://arxiv.org/pdf/2109.01652v5 && echo "[48/83] 2109.01652v5" &
curl -s -k -L -o 2111.00396v3.pdf https://arxiv.org/pdf/2111.00396v3 && echo "[49/83] 2111.00396v3" &
curl -s -k -L -o 2112.04426v3.pdf https://arxiv.org/pdf/2112.04426v3 && echo "[50/83] 2112.04426v3" &
wait
sleep 2

curl -s -k -L -o 2112.10508v2.pdf https://arxiv.org/pdf/2112.10508v2 && echo "[51/83] 2112.10508v2" &
curl -s -k -L -o 2112.10752v2.pdf https://arxiv.org/pdf/2112.10752v2 && echo "[52/83] 2112.10752v2" &
curl -s -k -L -o 2201.11903v6.pdf https://arxiv.org/pdf/2201.11903v6 && echo "[53/83] 2201.11903v6" &
curl -s -k -L -o 2202.07646v4.pdf https://arxiv.org/pdf/2202.07646v4 && echo "[54/83] 2202.07646v4" &
curl -s -k -L -o 2203.02155v1.pdf https://arxiv.org/pdf/2203.02155v1 && echo "[55/83] 2203.02155v1" &
wait
sleep 2

curl -s -k -L -o 2203.15556v1.pdf https://arxiv.org/pdf/2203.15556v1 && echo "[56/83] 2203.15556v1" &
curl -s -k -L -o 2204.02311v5.pdf https://arxiv.org/pdf/2204.02311v5 && echo "[57/83] 2204.02311v5" &
curl -s -k -L -o 2205.14135v2.pdf https://arxiv.org/pdf/2205.14135v2 && echo "[58/83] 2205.14135v2" &
curl -s -k -L -o 2206.07682v2.pdf https://arxiv.org/pdf/2206.07682v2 && echo "[59/83] 2206.07682v2" &
curl -s -k -L -o 2208.07339v2.pdf https://arxiv.org/pdf/2208.07339v2 && echo "[60/83] 2208.07339v2" &
wait
sleep 2

curl -s -k -L -o 2210.03629v3.pdf https://arxiv.org/pdf/2210.03629v3 && echo "[61/83] 2210.03629v3" &
curl -s -k -L -o 2211.17192v2.pdf https://arxiv.org/pdf/2211.17192v2 && echo "[62/83] 2211.17192v2" &
curl -s -k -L -o 2212.04356v1.pdf https://arxiv.org/pdf/2212.04356v1 && echo "[63/83] 2212.04356v1" &
curl -s -k -L -o 2212.08073v1.pdf https://arxiv.org/pdf/2212.08073v1 && echo "[64/83] 2212.08073v1" &
curl -s -k -L -o 2212.10560v2.pdf https://arxiv.org/pdf/2212.10560v2 && echo "[65/83] 2212.10560v2" &
wait
sleep 2

curl -s -k -L -o 2302.04761v1.pdf https://arxiv.org/pdf/2302.04761v1 && echo "[66/83] 2302.04761v1" &
curl -s -k -L -o 2302.13971v1.pdf https://arxiv.org/pdf/2302.13971v1 && echo "[67/83] 2302.13971v1" &
curl -s -k -L -o 2303.08774v6.pdf https://arxiv.org/pdf/2303.08774v6 && echo "[68/83] 2303.08774v6" &
curl -s -k -L -o 2303.16199v1.pdf https://arxiv.org/pdf/2303.16199v1 && echo "[69/83] 2303.16199v1" &
curl -s -k -L -o 2305.10601v2.pdf https://arxiv.org/pdf/2305.10601v2 && echo "[70/83] 2305.10601v2" &
wait
sleep 2

curl -s -k -L -o 2305.13245v3.pdf https://arxiv.org/pdf/2305.13245v3 && echo "[71/83] 2305.13245v3" &
curl -s -k -L -o 2305.14314v1.pdf https://arxiv.org/pdf/2305.14314v1 && echo "[72/83] 2305.14314v1" &
curl -s -k -L -o 2305.18290v2.pdf https://arxiv.org/pdf/2305.18290v2 && echo "[73/83] 2305.18290v2" &
curl -s -k -L -o 2306.01708v2.pdf https://arxiv.org/pdf/2306.01708v2 && echo "[74/83] 2306.01708v2" &
curl -s -k -L -o 2306.05685v4.pdf https://arxiv.org/pdf/2306.05685v4 && echo "[75/83] 2306.05685v4" &
wait
sleep 2

curl -s -k -L -o 2307.09288v2.pdf https://arxiv.org/pdf/2307.09288v2 && echo "[76/83] 2307.09288v2" &
curl -s -k -L -o 2309.05463v2.pdf https://arxiv.org/pdf/2309.05463v2 && echo "[77/83] 2309.05463v2" &
curl -s -k -L -o 2309.07597v4.pdf https://arxiv.org/pdf/2309.07597v4 && echo "[78/83] 2309.07597v4" &
curl -s -k -L -o 2309.15217v1.pdf https://arxiv.org/pdf/2309.15217v1 && echo "[79/83] 2309.15217v1" &
curl -s -k -L -o 2309.17453v3.pdf https://arxiv.org/pdf/2309.17453v3 && echo "[80/83] 2309.17453v3" &
wait
sleep 2

curl -s -k -L -o 2310.06825v1.pdf https://arxiv.org/pdf/2310.06825v1 && echo "[81/83] 2310.06825v1" &
curl -s -k -L -o 2312.00752v2.pdf https://arxiv.org/pdf/2312.00752v2 && echo "[82/83] 2312.00752v2" &
curl -s -k -L -o 2401.04088v1.pdf https://arxiv.org/pdf/2401.04088v1 && echo "[83/83] 2401.04088v1" &
wait

echo ""
echo "Done! Downloaded papers."
ls -1 *.pdf | wc -l | xargs -I{} echo "Total PDFs in data/papers/: {}"
