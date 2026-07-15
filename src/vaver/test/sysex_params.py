"""DX7 SysEx parameter automated test harness with reference FM synthesizer.

References:
  - google/music-synthesizer-for-android (msfa) – Apache-2.0
    https://github.com/google/music-synthesizer-for-android
  - asb2m10/dexed (GPL-3.0) – closely models DX7
    https://github.com/asb2m10/dexed
"""

from __future__ import annotations

import csv
import math
import os
import random
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

from vaver.test.envelope_data import (
    LEVEL_TABLE,
    interpolate_table,
    get_level_amplitude,
    DB_PER_LEVEL_STEP,
    R1_ATTACK_TABLE, R2_TIME_TABLE, R3_TIME_TABLE, R4_TIME_TABLE,
    RELEASE_L0_AMP,
)

import click
import numpy as np

from vaver.audio.capture import AudioCapture
from vaver.audio.device import find_fm1_audio
from vaver.midi.port import MidiPort
from vaver.test.analyzer import analyze_change, spectral_diff
from vaver.test.results import ResultStore


# ---------------------------------------------------------------------------
# 1.5  DX7 synthesis engine components (LFO, Pitch EG, modulation matrix)
# ---------------------------------------------------------------------------

# ---- LFO ----
# msfa lfo.cc rate table (99 entries, Hz)
_LFO_RATE_HZ = [
    0.062541, 0.125031, 0.187504, 0.249977, 0.312393, 0.374859, 0.437379, 0.499955,
    0.562581, 0.625260, 0.687995, 0.750788, 0.813642, 0.876560, 0.939545, 1.002600,
    1.065728, 1.128933, 1.192218, 1.255587, 1.319043, 1.382590, 1.446232, 1.509971,
    1.573811, 1.637757, 1.701811, 1.765978, 1.830262, 1.894666, 1.959194, 2.023850,
    2.088638, 2.153561, 2.218624, 2.283830, 2.349184, 2.414689, 2.480351, 2.546172,
    2.612156, 2.678308, 2.744632, 2.811133, 2.877814, 3.044681, 3.112192, 3.179888,
    3.247775, 3.315856, 3.384136, 3.452619, 3.521310, 3.590212, 3.659331, 3.728670,
    3.798234, 3.868028, 3.938056, 4.008322, 4.078831, 4.149587, 4.220596, 4.291862,
    4.363389, 4.435183, 4.507248, 4.579588, 4.652209, 4.725115, 4.798310, 4.871801,
    5.018656, 5.092915, 5.167480, 5.242356, 5.317548, 5.393061, 5.468900, 5.545069,
    5.621575, 5.698422, 5.775616, 5.853162, 5.931065, 6.009330, 6.087963, 6.166968,
    6.246352, 6.326118, 6.406273, 6.486822, 6.567769, 6.649121, 6.730882, 6.813058,
    6.895655, 6.978677, 7.062130, 7.146018, 7.230348, 7.315125, 7.400353, 7.486040,
    7.572190, 7.658810, 7.745905, 7.833480, 7.921543, 8.010098, 8.099152, 8.188711,
    8.278779, 8.369364, 8.460470, 8.552105, 8.644274, 8.736983, 8.830238, 8.924045,
    9.018411, 9.113341, 9.208842, 9.304920, 9.401581, 9.498831, 9.596676, 9.695124,
    9.794179, 9.893850, 9.994143, 10.095065, 10.196622, 10.298822, 10.401670, 10.505174,
    10.609341, 10.714178, 10.819691, 10.925887, 11.032773, 11.140356, 11.248643, 11.357642,
    11.467359, 11.577803, 11.688980, 11.800898, 11.913564, 12.026986, 12.141171, 12.256127,
    12.371861, 12.488380, 12.605693, 12.723807, 12.842729, 12.962468, 13.083032, 13.204428,
    13.326665, 13.449750, 13.573690, 13.698494, 13.824170, 13.950726, 14.078170, 14.206511,
    14.335757, 14.465915, 14.596995, 14.729005, 14.861953, 14.995848, 15.130698, 15.266513,
    15.403300, 15.541069, 15.679828, 15.819585, 15.960350, 16.102131, 16.244938, 16.388778,
    16.533662, 16.679598, 16.826597, 16.974666, 17.123816, 17.274055, 17.425393, 17.577840,
    17.731404, 17.886095, 18.041923, 18.198897, 18.357027, 18.516321, 18.676790, 18.838443,
    19.001289, 19.165339, 19.330601, 19.497086, 19.664804, 19.833765, 20.003978, 20.175455,
    20.348205, 20.522239, 20.697566, 20.874198, 21.052145, 21.231418, 21.412028, 21.593986,
    21.777304, 21.961991, 22.148060, 22.335521, 22.524387, 22.714668, 22.906377, 23.099525,
    23.294124, 23.490186, 23.687722, 23.886746, 24.087268, 24.289302, 24.492859, 24.697952,
    24.904594, 25.112798, 25.322576, 25.533942, 25.746908, 25.961488, 26.177694, 26.395540,
    26.615040, 26.836206, 27.059054, 27.283595, 27.509845, 27.737815, 27.967520, 28.198974,
    28.432191, 28.667184, 28.903969, 29.142559, 29.382969, 29.625213, 29.869307, 30.115264,
    30.363099, 30.612828, 30.864464, 31.118023, 31.373521, 31.630973, 31.890396, 32.151804,
    32.415216, 32.680647, 32.948113, 33.217631, 33.489218, 33.762890, 34.038665, 34.316560,
    34.596591, 34.878777, 35.163134, 35.449681, 35.738434, 36.029412, 36.322632, 36.618113,
    36.915871, 37.215927, 37.518298, 37.823003, 38.130062, 38.439492, 38.751313, 39.065543,
    39.382203, 39.701310, 40.022886, 40.346950, 40.673521, 41.002620, 41.334268, 41.668484,
    42.005288, 42.344701, 42.686744, 43.031437, 43.378802, 43.728859, 44.081630, 44.437135,
    44.795396, 45.156434, 45.520271, 45.886928, 46.256428, 46.628793, 47.004045, 47.382207,
    47.763300, 48.147347, 48.534371, 48.924395, 49.317442, 49.713534, 50.112696, 50.514949,
    50.920319, 51.328828, 51.740500, 52.155358, 52.573427, 52.994730, 53.419291, 53.847134,
    54.278283, 54.712763, 55.150598, 55.591814, 56.036434, 56.484485, 56.935992, 57.390980,
    57.849475, 58.311503, 58.777090, 59.246262, 59.719045, 60.195466, 60.675550, 61.159326,
    61.646820, 62.138059, 62.633071, 63.131882, 63.634520, 64.141013, 64.651388, 65.165674,
    65.683899, 66.206090, 66.732276, 67.262485, 67.796747, 68.335089, 68.877542, 69.424133,
    70.074893, 70.629859, 71.188998, 71.752339, 72.319912, 72.891745, 73.467870, 74.048315,
    74.633113, 75.222293, 75.815887, 76.413926, 77.016440, 77.623463, 78.235025, 78.851158,
    79.471896, 80.097268, 80.727308, 81.362047, 82.001519, 82.645758, 83.294797, 83.948670,
    84.607412, 85.271055, 85.939634, 86.613183, 87.291738, 87.975333, 88.664005, 89.357788,
    90.056719, 90.760833, 91.470167, 92.184757, 92.904641, 93.629854, 94.360434, 95.096419,
    95.837846, 96.584751, 97.337173, 98.095150, 98.858720, 99.627920, 100.402788, 101.183364,
    101.969685, 102.761790, 103.559718, 104.363507, 105.173197, 105.988826, 106.810434, 107.638061,
    108.471745, 109.311527, 110.157445, 111.009540, 111.867851, 112.732419, 113.603282, 114.480482,
    115.364058, 116.254052, 117.150503, 118.053454, 118.962944, 119.879015, 120.801709, 121.731066,
    122.667129, 123.609938, 124.559536, 125.515964, 126.479264, 127.449478, 128.426648, 129.410816,
    130.402025, 131.400308, 132.405709, 133.418269, 134.438033, 135.465043, 136.499344, 137.540978,
    138.589990, 139.646423, 140.710322, 141.781731, 142.860696, 143.947261, 145.041471, 146.143371,
    147.253008, 148.370426, 149.495672, 150.628792, 151.769832, 152.918840, 154.075862, 155.240945,
    156.414138, 157.595487, 158.785042, 159.982850, 161.188961, 162.403423, 163.626286, 164.857598,
    166.097409, 167.345770, 168.602730, 169.868339, 171.142648, 172.425708, 173.717569, 175.018282,
    176.327898, 177.646469, 178.974046, 180.310682, 181.656428, 183.011338, 184.375464, 185.748859,
    187.131577, 188.523672, 189.925198, 191.336209, 192.756759, 194.186903, 195.626695, 197.076191,
    198.535445, 200.004514, 201.483454, 202.972319, 204.471168, 205.980057, 207.499044, 209.028185,
    210.567538, 212.117162, 213.677114, 215.247454, 216.828240, 218.419531, 220.021386, 221.633863,
    223.257022, 224.890921, 226.535621, 228.191181, 229.857661, 231.535121, 233.223620, 234.923220,
    236.633979, 238.355960, 240.089222, 241.833828, 243.589837, 245.357313, 247.136318, 248.926915,
    250.729168, 252.543140, 254.368896, 256.206500, 258.056017, 259.917511, 261.791049, 263.676694,
    265.574512, 267.484569, 269.406930, 271.341663, 273.288834, 275.248511, 277.220760, 279.205649,
    281.203245, 283.213618, 285.236836, 287.272966, 289.322078, 291.384240, 293.459523, 295.547995,
    297.649728, 299.764793, 301.893260, 304.035202, 306.190691, 308.359800, 310.542602, 312.739170,
    314.949578, 317.173900, 319.412211, 321.664585, 323.931098, 326.211826, 328.506843, 330.816226,
    333.140050, 335.478393, 337.831330, 340.198938, 342.581294, 344.978475, 347.390558, 349.817622,
    352.259744, 354.717003, 357.189476, 359.677244, 362.180385, 364.698980, 367.233108, 369.782850,
    372.348286, 374.929497, 377.526564, 380.139568, 382.768593, 385.413720, 388.075031, 390.752609,
    393.446537, 396.156899, 398.883778, 401.627259, 404.387427, 407.164366, 409.958161, 412.768897,
    415.596660, 418.441535, 421.303609, 424.182967, 427.079696, 429.993884, 432.925618, 435.874986,
    438.842076, 441.826976, 444.829775, 447.850560, 450.889421, 453.946447, 457.021728, 460.115354,
    463.227416, 466.358005, 469.507212, 472.675128, 475.861846, 479.067458, 482.292057, 485.535736,
    488.798589, 492.080710, 495.382192, 498.703130, 502.043618, 505.403752, 508.783628, 512.183341,
    515.602988, 519.042666, 522.502472, 525.982504, 529.482860, 533.003639, 536.544939, 540.106860,
    543.689500, 547.292959, 550.917337, 554.562734, 558.229251, 561.916989, 565.626049, 569.356532,
    573.108540, 576.882175, 580.677538, 584.494733, 588.333861, 592.195026, 596.078331, 599.983879,
    603.911774, 607.862120, 611.835021, 615.830583, 619.848910, 623.890108, 627.954282, 632.041539,
    636.151985, 640.285728, 644.442875, 648.623534, 652.827812, 657.055818, 661.307661, 665.583449,
    669.883292, 674.207300, 678.555582, 682.928249, 687.325412, 691.747181, 696.193668, 700.664984,
    705.161241, 709.682550, 714.229024, 718.800775, 723.397917, 728.020563, 732.668826, 737.342820,
    742.042659, 746.768458, 751.520332, 756.298397, 761.102768, 765.933562, 770.790895, 775.674884,
    780.585646, 785.523299, 790.487960, 795.479748, 800.498781, 805.545178, 810.619058, 815.720541,
    820.849746, 826.006793, 831.191803, 836.404897, 841.646195, 846.915819, 852.213890, 857.540529,
    862.895859, 868.280000, 873.693076, 879.135208, 884.606521, 890.107136, 895.637078, 901.196470,
    906.785335, 912.403799, 918.051985, 923.730019, 929.438025, 935.176130, 940.944460, 946.743142,
    952.572302, 958.432068, 964.322567, 970.243927, 976.196275, 982.179740, 988.194450, 994.240535,
    1000.318123, 1006.427344, 1012.568327, 1018.741203, 1024.946102, 1031.183155, 1037.452493,
    1043.754247, 1050.088550, 1056.455533, 1062.855330, 1069.288072, 1075.753894, 1082.252928,
    1088.785308, 1095.351168, 1101.950644, 1108.583870, 1115.250982, 1121.952115, 1128.687405,
    1135.456988, 1142.260999, 1149.099576, 1155.972855, 1162.880973, 1169.824069, 1176.802279,
    1183.815742, 1190.864597, 1197.948982, 1205.069037, 1212.224900, 1219.416712, 1226.644611,
    1233.908740, 1241.209237, 1248.546245, 1255.919905, 1263.330361, 1270.777755, 1278.262233,
    1285.783938, 1293.343015, 1300.939608, 1308.573862, 1316.245923, 1323.955936, 1331.704048,
    1339.490406, 1347.315156, 1355.178447, 1363.080427, 1371.021245, 1379.001050, 1387.019991,
    1395.078218, 1403.175881, 1411.313130, 1419.490117, 1427.706993, 1435.963910, 1444.261021,
    1452.598478, 1460.976434, 1469.395043, 1477.854458, 1486.354834, 1494.896325, 1503.479087,
    1512.103275, 1520.769045, 1529.476554, 1538.225958, 1547.017416, 1555.851084, 1564.727122,
    1573.645688, 1582.606941, 1591.611040, 1600.658145, 1609.748416, 1618.882013, 1628.059098,
    1637.279831, 1646.544375, 1655.852891, 1665.205542, 1674.602491, 1684.043900, 1693.529934,
    1703.060756, 1712.636532, 1722.257426, 1731.923604, 1741.635232, 1751.392476, 1761.195502,
    1771.044478, 1780.939570, 1790.880946, 1800.868774, 1810.903223, 1820.984461, 1831.112658,
    1841.287984, 1851.510609, 1861.780704, 1872.098439, 1882.463987, 1892.877519, 1903.339208,
    1913.849227, 1924.407750, 1935.014950, 1945.671003, 1956.376083, 1967.130366, 1977.934027,
    1988.787243, 1999.690181, 2010.643019, 2021.645934, 2032.699106, 2043.802712, 2054.956933,
    2066.161948, 2077.417937, 2088.725081, 2100.083561, 2111.493559, 2122.955256, 2134.468836,
    2146.034480, 2157.652372, 2169.322696, 2181.045636, 2192.821377, 2204.650104, 2216.532003,
    2228.467260, 2240.456062, 2252.498596, 2264.595050, 2276.745610, 2288.950465, 2301.209803,
    2313.523813, 2325.892683, 2338.316603, 2350.795762, 2363.330351, 2375.920561, 2388.566582,
    2401.268606, 2414.036825, 2426.871432, 2439.772620, 2452.740483, 2465.775215, 2478.877011,
    2492.046065, 2505.282573, 2518.586730, 2531.958734, 2545.398781, 2558.907069, 2572.483795,
    2586.129158, 2599.843356, 2613.626589, 2627.479056, 2641.400958, 2655.392494, 2669.453866,
    2683.585275, 2697.786923, 2712.059011, 2726.401743, 2740.815321, 2755.299950, 2769.855832,
    2784.483173, 2799.182178, 2813.953054, 2828.796007, 2843.711245, 2858.698976, 2873.759407,
    2888.892748, 2904.099106, 2919.378693, 2934.731617, 2950.157990, 2965.657922, 2981.231527,
    2996.878914, 3012.600197, 3028.395488, 3044.264901, 3060.208550, 3076.226549, 3092.319014,
    3108.486060, 3124.727803, 3141.044359, 3157.435843, 3173.902374, 3190.444067, 3207.061040,
    3223.753409, 3240.521293, 3257.364809, 3274.284076, 3291.279212, 3308.350338, 3325.497573,
    3342.721037, 3360.020850, 3377.397133, 3394.850007, 3412.379593, 3429.986013, 3447.669388,
    3465.429841, 3483.267493, 3501.182468, 3519.174887, 3537.244874, 3555.392551, 3573.618043,
    3591.921472, 3610.302963, 3628.762639, 3647.300627, 3665.917050, 3684.612036, 3703.385710,
    3722.238200, 3741.169631, 3760.180132, 3779.269829, 3798.438852, 3817.687327, 3837.015385,
    3856.423154, 3875.910764, 3895.478343, 3915.126023, 3934.853932, 3954.662202, 3974.550964,
    3994.520351, 4014.570495, 4034.701530, 4054.913589, 4075.206807, 4095.581318, 4116.037257,
    4136.574760, 4157.193962, 4177.894999, 4198.678008, 4219.542125, 4240.487488, 4261.514233,
    4282.622499, 4303.812323, 4325.083845, 4346.437202, 4367.872533, 4389.389977, 4410.989673,
    4432.671760, 4454.436378, 4476.283666, 4498.213765, 4520.226815, 4542.322957, 4564.502331,
    4586.765079, 4609.111343, 4631.541265, 4654.054988, 4676.652653, 4699.334404, 4722.100384,
    4744.950736, 4767.885604, 4790.905132, 4814.009465, 4837.198748, 4860.473126, 4883.832745,
    4907.277751, 4930.808290, 4954.424510, 4978.126557, 5001.914579, 5025.788724, 5049.749139,
    5073.795873, 5097.929075, 5122.148894, 5146.455379, 5170.848680, 5195.328846, 5219.895928,
    5244.549975, 5269.291038, 5294.119168, 5319.034416, 5344.036833, 5369.126472, 5394.303384,
    5419.567621, 5444.919235, 5470.358279, 5495.884806, 5521.498869, 5547.200521, 5572.989816,
    5598.866808, 5624.831551, 5650.884100, 5677.024508, 5703.252831, 5729.569124, 5755.973443,
    5782.465843, 5809.046381, 5835.715112, 5862.472094, 5889.317383, 5916.251037, 5943.273113,
    5970.383670, 5997.582765, 6024.870456, 6052.246803, 6079.711863, 6107.265697, 6134.908363,
    6162.639921, 6190.460429, 6218.369949, 6246.368539, 6274.456261, 6302.633175, 6330.899342,
    6359.254823, 6387.699680, 6416.233974, 6444.857768, 6473.571123, 6502.374102, 6531.266767,
    6560.249181, 6589.321407, 6618.483509, 6647.735550, 6677.077594, 6706.509706, 6736.031950,
    6765.644391, 6795.347094, 6825.140125, 6855.023550, 6884.997434, 6915.061845, 6945.216848,
    6975.462511, 7005.798891, 7036.226054, 7066.744069, 7097.353003, 7128.052924, 7158.843900,
    7189.725999, 7220.699289, 7251.763840, 7282.919720, 7314.167000, 7345.505749, 7376.936037,
    7408.457934, 7440.071511, 7471.776838, 7503.573986, 7535.463026, 7567.444029, 7599.517067,
    7631.682211, 7663.939534, 7696.289107, 7728.731003, 7761.265294, 7793.892053, 7826.611353,
    7859.423266, 7892.327866, 7925.325227, 7958.415422, 7991.598525, 8024.874611, 8058.243753,
    8091.706028, 8125.261509, 8158.910273, 8192.652394, 8226.487948, 8260.417010, 8294.439656,
    8328.555962, 8362.766005, 8397.069861, 8431.467606, 8465.959318, 8500.545073, 8535.224949,
    8570.999022, 8606.867371, 8642.830074, 8678.887210, 8715.038857, 8751.285094, 8787.625999,
    8824.061653, 8860.592134, 8897.217523, 8933.937898, 8970.753340, 9007.663929, 9044.669747,
    9081.770873, 9118.967390, 9156.259378, 9193.646920, 9231.130096, 9268.708988, 9306.383679,
    9344.154250, 9382.020784, 9419.983363, 9458.042071, 9496.196990, 9534.448204, 9572.795797,
    9611.239851, 9649.780451, 9688.417680, 9727.151622, 9765.982362, 9804.909984, 9843.934574,
    9883.056215, 9922.274992, 9961.590990, 10000.0,
]

# LFO waveform types
LFO_TRIANGLE = 0
LFO_SAW_DOWN = 1
LFO_SAW_UP = 2
LFO_SQUARE = 3
LFO_SINE = 4
LFO_S_HOLD = 5


class LFO:
    """DX7 LFO – floating-point implementation based on msfa."""

    def __init__(self, sr: int = 44100):
        self.sr = sr
        self._lfo_ratio = 4437500000.0 * 6 / sr  # N=6 (block size)
        self._unit = sr * 25190424.0 / sr + 0.5  # = 25190424.0
        self.phase = 0.0       # Q32 normalized (0..1)
        self.delta = 0.0       # phase increment per sample
        self.waveform = 0
        self.rand_state = 12345
        self.sync = False
        self._delay_state = 0.0
        self._delay_inc = 0.0
        self._delay_inc2 = 0.0
        self._active = False

    def configure(self, rate: int = 35, delay: int = 0,
                  waveform: int = 0, sync: bool = False) -> None:
        self.waveform = waveform & 0x07
        self.sync = sync
        rate_idx = max(0, min(98, rate))
        self.delta = _LFO_RATE_HZ[rate_idx] * self._lfo_ratio
        # Delay encoding (msfa lfo.cc lines 72-84)
        if delay >= 99:
            self._delay_inc = 0.0  # effectively no delay
            self._delay_inc2 = 0.0
        else:
            a = (16 + (delay & 15)) << (1 + (delay >> 4))
            self._delay_inc = self._unit * a
            self._delay_inc2 = self._delay_inc * 0.5  # fade slope

    def keydown(self) -> None:
        self.phase = (1 << 31) - 1  # near-zero in Q32
        self._delay_state = 0.0
        self._active = True

    def render(self, n_samples: int) -> np.ndarray:
        if not self._active:
            return np.zeros(n_samples, dtype=np.float32)
        out = np.zeros(n_samples, dtype=np.float64)
        phase = self.phase
        delta = self.delta
        delay_state = self._delay_state
        delay_inc = self._delay_inc
        delay_inc2 = self._delay_inc2
        waveform = self.waveform
        rand_state = self.rand_state

        for i in range(n_samples):
            # Delay fade-in
            if delay_inc > 0:
                delay_state += delay_inc
                if delay_state >= (1 << 32):
                    delay_state = (1 << 32) - 1
                    delay_inc = 0.0
            else:
                delay_state = (1 << 32) - 1

            delay_val = delay_state / (1 << 32)  # 0..1

            # Waveform generation (msfa lfo.cc lines 46-70)
            phase_q32 = int(phase)
            if waveform == LFO_TRIANGLE:
                x = phase_q32 >> 7
                x = x ^ (-(phase_q32 >> 31))
                x = x & ((1 << 24) - 1)
                val = (x / (1 << 24)) * 2.0 - 1.0
            elif waveform == LFO_SAW_DOWN:
                x = ((~phase_q32) ^ (1 << 31)) >> 8
                val = (x / (1 << 24)) * 2.0 - 1.0
            elif waveform == LFO_SAW_UP:
                x = (phase_q32 ^ (1 << 31)) >> 8
                val = (x / (1 << 24)) * 2.0 - 1.0
            elif waveform == LFO_SQUARE:
                x = ((~phase_q32) >> 7) & (1 << 24)
                val = (x / (1 << 24)) * 2.0 - 1.0
            elif waveform == LFO_SINE:
                # msfa: (1<<23) + (Sin::lookup(phase_ >> 8) >> 1)
                # float equivalent: sin(2*pi*phase) in [-1,1]
                val = math.sin(2.0 * math.pi * (phase % 1.0))
            elif waveform == LFO_S_HOLD:
                if (phase_q32 >> 8) < (delta * 256):
                    rand_state = (rand_state * 179 + 17) & 0xFF
                    val = (rand_state / 128.0) - 1.0
                else:
                    val = out[i - 1] if i > 0 else 0.0
            else:
                val = 0.0

            out[i] = val * delay_val
            phase += delta
            if phase >= (1 << 32):
                phase -= (1 << 32)

        self.phase = phase
        self._delay_state = delay_state
        self._delay_inc = delay_inc
        self.rand_state = rand_state
        return out.astype(np.float32)


# ---- Pitch Envelope ----
# msfa pitchenv.cc: pitchenv_tab maps DX7 level (0-99) to semitone offset
# Level 50 = 0 cents, level 0 = min, level 99 = max
_PITCH_ENV_LEVEL_TAB = [
    -128, -116, -104, -95, -85, -76, -68, -61, -56, -52,
    -49, -46, -43, -41, -39, -37, -35, -33, -32, -31,
    -30, -29, -28, -27, -26, -25, -24, -23, -22, -21,
    -20, -19, -18, -17, -16, -15, -14, -13, -12, -11,
    -10, -9, -8, -7, -6, -5, -4, -3, -2, -1,
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
    10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
    20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
    30, 31, 32, 33, 34, 35, 38, 40, 43, 46,
    49, 53, 58, 65, 73, 82, 92, 103, 115, 127,
]
assert len(_PITCH_ENV_LEVEL_TAB) == 100, f"Pitch EG table has {len(_PITCH_ENV_LEVEL_TAB)} entries, expected 100"

# pitchenv_rate maps DX7 rate (0-99) to increment step
_PITCH_ENV_RATE_TAB = [
    1, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11,
    12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17, 18, 18, 19, 19, 20, 20,
    21, 21, 22, 22, 23, 23, 24, 24, 25, 25, 26, 26, 27, 27, 28, 28, 29, 29,
    30, 30, 31, 31, 32, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37, 38, 38,
    39, 39, 40, 40, 41, 41, 42, 42, 43, 43, 44, 44, 45, 45, 46, 46, 47, 47,
    48, 48, 49, 49, 50, 50, 51, 51, 52, 52, 53, 53, 54, 54, 55, 55, 56, 56,
    57, 57, 58, 58, 59, 59, 60, 60, 61, 61, 62, 62, 63, 63,
]


class PitchEnvelope:
    """DX7 Pitch Envelope – 4-segment, output in Q24/octave."""

    def __init__(self, sr: int = 44100):
        self.sr = sr
        self.unit = 64 * (1 << 24) / (21.3 * sr) + 0.5
        self.rates = [0, 0, 0, 0]
        self.levels = [50, 50, 50, 50]
        self._level = 0.0      # current level (Q24)
        self._target = 0.0     # target level (Q24)
        self._inc = 0.0        # increment per step
        self._ix = 4           # current segment (0-3, 4=done)
        self._rising = False
        self._active = False

    def configure(self, rates: list[int], levels: list[int]) -> None:
        self.rates = [max(0, min(99, r)) for r in rates]
        self.levels = [max(0, min(99, l)) for l in levels]
        self._level = _PITCH_ENV_LEVEL_TAB[self.levels[3]] * (1 << 19)
        self._target = self._level
        self._ix = 4
        self._rising = False
        self._active = True

    def keydown(self, down: bool = True) -> None:
        if down:
            self._ix = 0
            self._level = _PITCH_ENV_LEVEL_TAB[self.levels[3]] * (1 << 19)
            self._advance(0)
        else:
            self._ix = 3
            self._advance(3)

    def note_off(self) -> None:
        """Trigger release phase."""
        self.keydown(False)

    def _advance(self, newix: int) -> None:
        self._ix = newix
        if self._ix < 4:
            self._target = _PITCH_ENV_LEVEL_TAB[self.levels[self._ix]] * (1 << 19)
            self._rising = self._target > self._level
            rate_idx = max(0, min(98, self.rates[self._ix]))
            self._inc = _PITCH_ENV_RATE_TAB[rate_idx] * self.unit

    def getsample(self) -> float:
        if self._ix >= 4:
            return self._level
        if self._rising:
            self._level += self._inc
            if self._level >= self._target:
                self._level = self._target
                next_ix = self._ix + 1
                if next_ix < 4:
                    self._advance(next_ix)
                else:
                    self._ix = 4
        else:
            self._level -= self._inc
            if self._level <= self._target:
                self._level = self._target
                next_ix = self._ix + 1
                if next_ix < 4:
                    self._advance(next_ix)
                else:
                    self._ix = 4
        return self._level


# ---- Algorithm routing abstraction ----
@dataclass
class OpRoute:
    inbus: int          # 0=none, 1=bus1, 2=bus2
    outbus: int         # 0=output, 1=bus1, 2=bus2
    add: bool           # carrier (additive output)
    feedback: bool      # self-feedback operator
    role: str           # "carrier", "modulator", "feedback"


@dataclass
class AlgorithmSpec:
    id: int
    ops: list[OpRoute]
    carriers: set[int]


def _parse_algo_flags(flags: list[int]) -> AlgorithmSpec:
    ops = []
    carriers = set()
    for f in flags:
        outbus = f & 0x03
        add = bool(f & 0x04)
        inbus = (f >> 4) & 0x03
        feedback = ((f & 0xC0) == 0xC0)
        if add:
            role = "carrier"
            carriers.add(len(ops))
        elif feedback:
            role = "feedback"
        else:
            role = "modulator"
        ops.append(OpRoute(inbus=inbus, outbus=outbus, add=add,
                           feedback=feedback, role=role))
    return AlgorithmSpec(id=0, ops=ops, carriers=carriers)


# Parse all 32 algorithms
ALGORITHMS_SPEC: list[AlgorithmSpec] = [
    _parse_algo_flags(alg) for alg in [
        [0xc1, 0x11, 0x11, 0x14, 0x01, 0x14],  # 1
        [0x01, 0x11, 0x11, 0x14, 0xc1, 0x14],  # 2
        [0xc1, 0x11, 0x14, 0x01, 0x11, 0x14],  # 3
        [0xc1, 0x11, 0x94, 0x01, 0x11, 0x14],  # 4
        [0xc1, 0x14, 0x01, 0x14, 0x01, 0x14],  # 5
        [0xc1, 0x94, 0x01, 0x14, 0x01, 0x14],  # 6
        [0xc1, 0x11, 0x05, 0x14, 0x01, 0x14],  # 7
        [0x01, 0x11, 0xc5, 0x14, 0x01, 0x14],  # 8
        [0x01, 0x11, 0x05, 0x14, 0xc1, 0x14],  # 9
        [0x01, 0x05, 0x14, 0xc1, 0x11, 0x14],  # 10
        [0xc1, 0x05, 0x14, 0x01, 0x11, 0x14],  # 11
        [0x01, 0x05, 0x05, 0x14, 0xc1, 0x14],  # 12
        [0xc1, 0x05, 0x05, 0x14, 0x01, 0x14],  # 13
        [0xc1, 0x05, 0x11, 0x14, 0x01, 0x14],  # 14
        [0x01, 0x05, 0x11, 0x14, 0xc1, 0x14],  # 15
        [0xc1, 0x11, 0x02, 0x25, 0x05, 0x14],  # 16
        [0x01, 0x11, 0x02, 0x25, 0xc5, 0x14],  # 17
        [0x01, 0x11, 0x11, 0xc5, 0x05, 0x14],  # 18
        [0xC1, 0x14, 0x14, 0x22, 0x21, 0x14],  # 19  FM-1: 3->2->1->out + OP6(fb)->OP4,OP5
        [0x01, 0x05, 0x14, 0xc1, 0x14, 0x14],  # 20
        [0x01, 0x14, 0x14, 0xc1, 0x14, 0x14],  # 21
        [0xc1, 0x14, 0x14, 0x14, 0x01, 0x14],  # 22
        [0xc1, 0x14, 0x14, 0x01, 0x14, 0x04],  # 23
        [0xc1, 0x14, 0x14, 0x14, 0x04, 0x04],  # 24
        [0xc1, 0x14, 0x14, 0x04, 0x04, 0x04],  # 25
        [0xc1, 0x05, 0x14, 0x01, 0x14, 0x04],  # 26
        [0x01, 0x05, 0x14, 0xc1, 0x14, 0x04],  # 27
        [0x04, 0xc1, 0x11, 0x14, 0x01, 0x14],  # 28
        [0xc1, 0x14, 0x01, 0x14, 0x04, 0x04],  # 29
        [0x04, 0xc1, 0x11, 0x14, 0x04, 0x04],  # 30
        [0xc1, 0x14, 0x04, 0x04, 0x04, 0x04],  # 31
        [0xc4, 0x04, 0x04, 0x04, 0x04, 0x04],  # 32
    ]
]
for i, spec in enumerate(ALGORITHMS_SPEC):
    spec.id = i + 1


# ---- Modulation matrix ----
@dataclass
class ModulationMatrix:
    """Connects LFO and Pitch EG to operator phase/amplitude."""
    pmd: int = 0           # 0-99 pitch modulation depth
    amd: int = 0           # 0-99 amplitude modulation depth
    pms: list[int] = None  # per-op pitch mod sensitivity (0-7)
    ams: list[int] = None  # per-op amp mod sensitivity (0-3)

    def __post_init__(self):
        if self.pms is None:
            self.pms = [4] * 6
        if self.ams is None:
            self.ams = [0] * 6

    def compute_pitch_mod(self, lfo_val: float, lfo_delay: float,
                          pitch_env: float) -> float:
        """Compute total pitch modulation.

        pitch_env is in Q19 units from PitchEnvelope (pitchenv_tab[level] << 19).
        Convert to a reasonable octave range and add LFO modulation.
        """
        # Convert pitch_env from Q19 to octaves
        # pitchenv_tab range is -128..+127, representing the full pitch EG range
        # Scale to ±1 octave base range (PMS will further scale)
        pitch_env_octaves = pitch_env / (1 << 19) * (1.0 / 8.0)

        # LFO part: lfo_val in [-1,1], center at 0
        lfo_signed = lfo_val
        pmod_lfo = abs(self.pmd * lfo_delay * (self.pms[0] if self.pms else 4) *
                       lfo_signed) * 0.02

        pmod_total = pitch_env_octaves + pmod_lfo
        return pmod_total

    def compute_amp_mod(self, lfo_val: float, lfo_delay: float) -> float:
        """Compute amplitude modulation (0..1)."""
        # msfa: amod = (amd * lfo_delay >> 8) * ((1<<24) - lfo_val) >> 24
        # lfo_val in [-1,1], invert for amplitude: higher LFO = lower amplitude
        lfo_inv = 1.0 - (lfo_val + 1.0) * 0.5  # 0..1, inverted
        amod = (self.amd / 99.0) * lfo_delay * lfo_inv * 0.25
        return min(1.0, amod)

    def apply_to_operator(self, op_idx: int, phase_inc: float,
                          pitch_mod: float, amp_mod: float) -> tuple[float, float]:
        """Apply modulations to operator.

        Returns (modified_phase_inc, gain_scale).
        """
        pms = self.pms[op_idx] if op_idx < len(self.pms) else 4
        ams = self.ams[op_idx] if op_idx < len(self.ams) else 0

        # Pitch mod: phase_inc *= (1 + pitch_mod * pms * 0.01)
        phase_mod = 1.0 + pitch_mod * pms * 0.01
        # Clamp to reasonable range
        phase_mod = max(0.1, min(10.0, phase_mod))

        # Amp mod: reduce gain based on ams
        gain_scale = 1.0
        if ams > 0 and amp_mod > 0:
            gain_scale = 1.0 - (amp_mod * ams * 0.25)
            gain_scale = max(0.0, min(1.0, gain_scale))

        return phase_inc * phase_mod, gain_scale


# ---------------------------------------------------------------------------
# 2.  DX7 voice-parameter metadata
# ---------------------------------------------------------------------------

DX7_VOICE_SIZE: int = 156

# DX7 param number → (name, min, max, screen_op, dx7_op, algo_role_hint)
# screen_op: 1-6  (FM-1 screen label)
# dx7_op:    1-6  (DX7 internal OP number, OP6 stored first in SysEx)
# algo_role: carrier / modulator / feedback / carrier_modulator

_OP_BASE = {6: 0, 5: 21, 4: 42, 3: 63, 2: 84, 1: 105}

_OP_FIELD_OFFSETS = {
    "Rate 1":       0,
    "Rate 2":       1,
    "Rate 3":       2,
    "Rate 4":       3,
    "Level 1":      4,
    "Level 2":      5,
    "Level 3":      6,
    "Level 4":      7,
    "BreakPoint":   8,
    "L Depth":      9,
    "R Depth":      10,
    "L Curve":      11,
    "R Curve":      12,
    "Detune":       13,
    "A ModSense":   14,
    "KeyVelocity":  15,
    "Out Level":    16,
    "OscMode":      17,
    "FreqCoarse":   18,
    "FreqFine":     19,
    "RateScale":    20,
}

_GLOBAL_PARAMS: dict[int, dict] = {
    126: {"name": "PE_R1", "min": 0, "max": 99, "screen_op": 0, "dx7_op": 0, "role": "pitch_eg"},
    127: {"name": "PE_R2", "min": 0, "max": 99, "screen_op": 0, "dx7_op": 0, "role": "pitch_eg"},
    128: {"name": "PE_R3", "min": 0, "max": 99, "screen_op": 0, "dx7_op": 0, "role": "pitch_eg"},
    129: {"name": "PE_R4", "min": 0, "max": 99, "screen_op": 0, "dx7_op": 0, "role": "pitch_eg"},
    130: {"name": "PE_L1", "min": 0, "max": 99, "screen_op": 0, "dx7_op": 0, "role": "pitch_eg"},
    131: {"name": "PE_L2", "min": 0, "max": 99, "screen_op": 0, "dx7_op": 0, "role": "pitch_eg"},
    132: {"name": "PE_L3", "min": 0, "max": 99, "screen_op": 0, "dx7_op": 0, "role": "pitch_eg"},
    133: {"name": "PE_L4", "min": 0, "max": 99, "screen_op": 0, "dx7_op": 0, "role": "pitch_eg"},
    134: {"name": "ALGORITHM", "min": 0, "max": 31, "screen_op": 0, "dx7_op": 0, "role": "global"},
    135: {"name": "FEEDBACK", "min": 0, "max": 7, "screen_op": 0, "dx7_op": 0, "role": "global"},
    136: {"name": "OSC_KEY_SYNC", "min": 0, "max": 1, "screen_op": 0, "dx7_op": 0, "role": "global"},
    137: {"name": "LFO_SPEED", "min": 0, "max": 99, "screen_op": 0, "dx7_op": 0, "role": "lfo"},
    138: {"name": "LFO_DELAY", "min": 0, "max": 99, "screen_op": 0, "dx7_op": 0, "role": "lfo"},
    139: {"name": "LFO_PM_DEPTH", "min": 0, "max": 99, "screen_op": 0, "dx7_op": 0, "role": "lfo"},
    140: {"name": "LFO_AM_DEPTH", "min": 0, "max": 99, "screen_op": 0, "dx7_op": 0, "role": "lfo"},
    141: {"name": "LFO_PM_SENS", "min": 0, "max": 7, "screen_op": 0, "dx7_op": 0, "role": "lfo"},
    142: {"name": "LFO_WAVE", "min": 0, "max": 5, "screen_op": 0, "dx7_op": 0, "role": "lfo"},
    143: {"name": "LFO_SYNC", "min": 0, "max": 1, "screen_op": 0, "dx7_op": 0, "role": "lfo"},
     144: {"name": "TRANSPOSE", "min": 0, "max": 48, "screen_op": 0, "dx7_op": 0, "role": "global"},
     145: {"name": "PB_RANGE", "min": 0, "max": 12, "screen_op": 0, "dx7_op": 0, "role": "global"},
     146: {"name": "PORTAMENTO_MODE", "min": 0, "max": 1, "screen_op": 0, "dx7_op": 0, "role": "global"},
     147: {"name": "PORTAMENTO_TIME", "min": 0, "max": 99, "screen_op": 0, "dx7_op": 0, "role": "global"},
     148: {"name": "LEGATO", "min": 0, "max": 1, "screen_op": 0, "dx7_op": 0, "role": "global"},
     149: {"name": "POLY_MODE", "min": 0, "max": 1, "screen_op": 0, "dx7_op": 0, "role": "global"},
     150: {"name": "UNUSED_150", "min": 0, "max": 127, "screen_op": 0, "dx7_op": 0, "role": "unused"},
     151: {"name": "UNUSED_151", "min": 0, "max": 127, "screen_op": 0, "dx7_op": 0, "role": "unused"},
     152: {"name": "UNUSED_152", "min": 0, "max": 127, "screen_op": 0, "dx7_op": 0, "role": "unused"},
     153: {"name": "UNUSED_153", "min": 0, "max": 127, "screen_op": 0, "dx7_op": 0, "role": "unused"},
     154: {"name": "UNUSED_154", "min": 0, "max": 127, "screen_op": 0, "dx7_op": 0, "role": "unused"},
     155: {"name": "OP_ON_OFF", "min": 0, "max": 63, "screen_op": 0, "dx7_op": 0, "role": "global"},
}

# Algorithm 19 (DX7 standard / msfa fm_core.cc)
# ops[0]=DX7 OP6(screen OP1), ops[1]=DX7 OP5(screen OP2), ..., ops[5]=DX7 OP1(screen OP6)
# FM-1 screen routing: 3->2->1->out chain + screen OP6(fb) + screen OP6->OP4 + screen OP6->OP5
# In DX7 terms: OP4->OP5->OP6(chain) + OP1(fb carrier) + OP3(carrier) + OP2(carrier)
ALGO19_FLAGS: list[int] = [0x12, 0x12, 0x14, 0x14, 0x12, 0xC1]

# Per-operator role in Algorithm 19
ALGO19_ROLES: dict[int, str] = {
    0: "feedback",       # OP6: self-feedback, writes to bus1
    1: "carrier",        # OP5: reads bus1, outputs to output
    2: "carrier",        # OP4: reads bus1, outputs to output
    3: "carrier",        # OP3: reads bus1, outputs to output
    4: "modulator",      # OP2: writes to bus2
    5: "carrier",        # OP1: reads bus2, outputs to output
}

# FM-1 screen OP numbering is reversed: screen OP1 = DX7 OP6, etc.
_SCREEN_OP_FROM_DX7 = {6: 1, 5: 2, 4: 3, 3: 4, 2: 5, 1: 6}


def _build_param_table() -> dict[int, dict]:
    table: dict[int, dict] = {}
    for dx7_op, base in _OP_BASE.items():
        screen_op = _SCREEN_OP_FROM_DX7[dx7_op]
        role = ALGO19_ROLES.get(dx7_op - 1, "unknown")  # dx7_op 6→index 0
        for field, offset in _OP_FIELD_OFFSETS.items():
            pn = base + offset
            table[pn] = {
                "name": f"OP{screen_op}_{field.replace(' ', '_').replace('.', '')}",
                "min": _field_min(field),
                "max": _field_max(field),
                "screen_op": screen_op,
                "dx7_op": dx7_op,
                "role": role,
            }
    table.update(_GLOBAL_PARAMS)
    return table


def _field_min(field: str) -> int:
    if field in ("BreakPoint",):
        return 0
    if field in ("L Curve", "R Curve", "OscMode"):
        return 0
    if field in ("Detune",):
        return 0  # stored 0-14, center=7
    if field in ("A ModSense", "KeyVelocity", "RateScale"):
        return 0
    if field in ("FreqCoarse",):
        return 0
    return 0


def _field_max(field: str) -> int:
    if field in ("BreakPoint",):
        return 127
    if field in ("L Curve", "R Curve"):
        return 3
    if field in ("OscMode",):
        return 1
    if field in ("Detune",):
        return 14
    if field in ("A ModSense", "KeyVelocity"):
        return 3 if field == "A ModSense" else 7
    if field in ("RateScale",):
        return 7
    if field in ("FreqCoarse",):
        return 31
    if field in ("FreqFine",):
        return 99
    if field in ("Out Level", "L Depth", "R Depth"):
        return 99
    return 99


PARAM_TABLE: dict[int, dict] = _build_param_table()


def get_param_meta(param_number: int) -> dict:
    if param_number not in PARAM_TABLE:
        raise KeyError(f"Unknown DX7 param number: {param_number}")
    return PARAM_TABLE[param_number]


def iter_all_params() -> List[int]:
    return sorted(PARAM_TABLE.keys())


# ---------------------------------------------------------------------------
# 2.  YAML → 156-byte voice buffer
# ---------------------------------------------------------------------------

# Note name → MIDI note number (C-1 = 0)
_NOTE_MAP = {
    "C-1": 0, "C#-1": 1, "D-1": 2, "D#-1": 3, "E-1": 4, "F-1": 5, "F#-1": 6, "G-1": 7,
    "G#-1": 8, "A-1": 9, "A#-1": 10, "B-1": 11,
    "C0": 12, "C#0": 13, "D0": 14, "D#0": 15, "E0": 16, "F0": 17, "F#0": 18, "G0": 19,
    "G#0": 20, "A0": 21, "A#0": 22, "B0": 23,
    "C1": 24, "C#1": 25, "D1": 26, "D#1": 27, "E1": 28, "F1": 29, "F#1": 30, "G1": 31,
    "G#1": 32, "A1": 33, "A#1": 34, "B1": 35,
    "C2": 36, "C#2": 37, "D2": 38, "D#2": 39, "E2": 40, "F2": 41, "F#2": 42, "G2": 43,
    "G#2": 44, "A2": 45, "A#2": 46, "B2": 47,
    "C3": 48, "C#3": 49, "D3": 50, "D#3": 51, "E3": 52, "F3": 53, "F#3": 54, "G3": 55,
    "G#3": 56, "A3": 57, "A#3": 58, "B3": 59,
    "C4": 60, "C#4": 61, "D4": 62, "D#4": 63, "E4": 64, "F4": 65, "F#4": 66, "G4": 67,
    "G#4": 68, "A4": 69, "A#4": 70, "B4": 71,
    "C5": 72, "C#5": 73, "D5": 74, "D#5": 75, "E5": 76, "F5": 77, "F#5": 78, "G5": 79,
    "G#5": 80, "A5": 81, "A#5": 82, "B5": 83,
    "C6": 84, "C#6": 85, "D6": 86, "D#6": 87, "E6": 88, "F6": 89, "F#6": 90, "G6": 91,
    "G#6": 92, "A6": 93, "A#6": 94, "B6": 95,
    "C7": 96,
}

_CURVE_MAP = {"-LN": 0, "-EX": 1, "+LN": 2, "+EX": 3}
_OSC_MODE_MAP = {"Ratio": 0, "Fix": 1}


def yaml_to_voice(data: dict) -> bytearray:
    """Convert the parsed YAML dict (001 PIANO 1.yaml format) to a 156-byte voice buffer."""
    voice = bytearray(DX7_VOICE_SIZE)

    for screen_op in range(1, 7):
        op_key = f"OP{screen_op}"
        op_data = data[op_key]
        # DX7 stores OP6 first (index 0), OP1 last (index 5)
        dx7_op = 7 - screen_op  # 1→6, 2→5, ..., 6→1
        base = _OP_BASE[dx7_op]

        voice[base + 0] = int(op_data["Rate 1"]) & 0x7F
        voice[base + 1] = int(op_data["Rate 2"]) & 0x7F
        voice[base + 2] = int(op_data["Rate 3"]) & 0x7F
        voice[base + 3] = int(op_data["Rate 4"]) & 0x7F
        voice[base + 4] = int(op_data["Level 1"]) & 0x7F
        voice[base + 5] = int(op_data["Level 2"]) & 0x7F
        voice[base + 6] = int(op_data["Level 3"]) & 0x7F
        voice[base + 7] = int(op_data["Level 4"]) & 0x7F

        bp_raw = op_data.get("BreakPoint", "A-1")
        if isinstance(bp_raw, str):
            voice[base + 8] = _NOTE_MAP.get(bp_raw.upper().replace("#", "#"), 0)
        else:
            voice[base + 8] = int(bp_raw) & 0x7F

        voice[base + 9] = int(op_data.get("L Depth", 0)) & 0x7F
        voice[base + 10] = int(op_data.get("R Depth", 0)) & 0x7F
        voice[base + 11] = _CURVE_MAP.get(op_data.get("L Curve", "-LN"), 0) & 0x03
        voice[base + 12] = _CURVE_MAP.get(op_data.get("R Curve", "-LN"), 0) & 0x03

        detune_signed = int(op_data.get("Detune", 0))
        voice[base + 13] = (detune_signed + 7) & 0x0F  # -7..+7 → 0..14

        voice[base + 14] = int(op_data.get("A ModSense", 0)) & 0x03
        voice[base + 15] = int(op_data.get("KeyVelocity", 0)) & 0x07

        outlevel_raw = int(op_data.get("Out Level", 0))
        voice[base + 16] = outlevel_raw & 0x7F

        voice[base + 17] = _OSC_MODE_MAP.get(op_data.get("OscMode", "Ratio"), 0) & 0x01
        voice[base + 18] = int(op_data.get("FreqCoarse", 1)) & 0x1F
        # FM-1 FreqFine: 0 = center (0 cents), 99 = +1 octave.
        # Unlike DX7 where 50 = center, FM-1 stores screen value directly.
        voice[base + 19] = int(op_data.get("FreqFine", 0)) & 0x7F
        voice[base + 20] = int(op_data.get("RateScale", 5)) & 0x07

    # Pitch EG
    pit = data.get("PIT", {})
    voice[126] = int(pit.get("Rate 1", 0)) & 0x7F
    voice[127] = int(pit.get("Rate 2", 0)) & 0x7F
    voice[128] = int(pit.get("Rate 3", 0)) & 0x7F
    voice[129] = int(pit.get("Rate 4", 0)) & 0x7F
    voice[130] = int(pit.get("Level 1", 0)) & 0x7F
    voice[131] = int(pit.get("Level 2", 0)) & 0x7F
    voice[132] = int(pit.get("Level 3", 0)) & 0x7F
    voice[133] = int(pit.get("Level 4", 0)) & 0x7F

    glo = data.get("GLO", {})
    voice[134] = (int(glo.get("Algorithm", 19)) - 1) & 0x1F  # 1-indexed in YAML, 0-indexed in SysEX
    voice[135] = (int(glo.get("Feedback", 0)) & 0x07) | ((1 if str(glo.get("Osc Sync", "OFF")).upper() in ("ON", "TRUE", "1") else 0) << 3)
    voice[144] = int(glo.get("Transpose", 24)) & 0x7F

    lfo = data.get("LFO", {})
    wave_map = {"Triangle": 0, "Saw Down": 1, "Saw Up": 2, "Square": 3, "Sine": 4, "S&Hold": 5}
    voice[137] = int(lfo.get("Speed", 35)) & 0x7F
    voice[138] = int(lfo.get("Delay", 0)) & 0x7F
    voice[139] = int(lfo.get("PMD", 0)) & 0x7F
    voice[140] = int(lfo.get("AMD", 0)) & 0x7F
    voice[141] = int(lfo.get("Pitch Sens", 4)) & 0x07
    voice[142] = wave_map.get(lfo.get("Wave", "Triangle"), 0) & 0x07
    voice[143] = (1 if lfo.get("LFO Sync") == "ON" else 0) & 0x01
    # OSC_SYNC in LFO section
    voice[136] = (1 if lfo.get("Osc Sync", "OFF") == "ON" else 0) & 0x01

    # All operators on
    voice[155] = 0x3F

    # FX section not in voice params
    return voice


def load_yaml_voice(path: str) -> bytearray:
    import yaml
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return yaml_to_voice(data)


def set_voice_param(voice: bytearray, param_number: int, value: int) -> None:
    if param_number < 0 or param_number >= DX7_VOICE_SIZE:
        raise ValueError(f"param_number {param_number} out of range 0-{DX7_VOICE_SIZE-1}")
    meta = PARAM_TABLE[param_number]
    v = max(meta["min"], min(meta["max"], value)) & 0x7F
    voice[param_number] = v


# ---------------------------------------------------------------------------
# 3.  DX7 FM synthesizer – clean floating-point implementation
#     Based on msfa (google/music-synthesizer-for-android) and dexed
# ---------------------------------------------------------------------------

# 32 algorithms: ops[0]=OP6 … ops[5]=OP1
# Flags: bit0-1=outbus(0=output,1=bus1,2=bus2), bit2=add,
#        bit4-5=inbus(0=none,1=bus1,2=bus2), bit6=fb_in, bit7=fb_out
ALGORITHMS: list[list[int]] = [
    [0xc1, 0x11, 0x11, 0x14, 0x01, 0x14],  # 1
    [0x01, 0x11, 0x11, 0x14, 0xc1, 0x14],  # 2
    [0xc1, 0x11, 0x14, 0x01, 0x11, 0x14],  # 3
    [0xc1, 0x11, 0x94, 0x01, 0x11, 0x14],  # 4
    [0xc1, 0x14, 0x01, 0x14, 0x01, 0x14],  # 5
    [0xc1, 0x94, 0x01, 0x14, 0x01, 0x14],  # 6
    [0xc1, 0x11, 0x05, 0x14, 0x01, 0x14],  # 7
    [0x01, 0x11, 0xc5, 0x14, 0x01, 0x14],  # 8
    [0x01, 0x11, 0x05, 0x14, 0xc1, 0x14],  # 9
    [0x01, 0x05, 0x14, 0xc1, 0x11, 0x14],  # 10
    [0xc1, 0x05, 0x14, 0x01, 0x11, 0x14],  # 11
    [0x01, 0x05, 0x05, 0x14, 0xc1, 0x14],  # 12
    [0xc1, 0x05, 0x05, 0x14, 0x01, 0x14],  # 13
    [0xc1, 0x05, 0x11, 0x14, 0x01, 0x14],  # 14
    [0x01, 0x05, 0x11, 0x14, 0xc1, 0x14],  # 15
    [0xc1, 0x11, 0x02, 0x25, 0x05, 0x14],  # 16
    [0x01, 0x11, 0x02, 0x25, 0xc5, 0x14],  # 17
    [0x01, 0x11, 0x11, 0xc5, 0x05, 0x14],  # 18
    [0xc1, 0x14, 0x14, 0x01, 0x11, 0x14],  # 19
    [0x01, 0x05, 0x14, 0xc1, 0x14, 0x14],  # 20
    [0x01, 0x14, 0x14, 0xc1, 0x14, 0x14],  # 21
    [0xc1, 0x14, 0x14, 0x14, 0x01, 0x14],  # 22
    [0xc1, 0x14, 0x14, 0x01, 0x14, 0x04],  # 23
    [0xc1, 0x14, 0x14, 0x14, 0x04, 0x04],  # 24
    [0xc1, 0x14, 0x14, 0x04, 0x04, 0x04],  # 25
    [0xc1, 0x05, 0x14, 0x01, 0x14, 0x04],  # 26
    [0x01, 0x05, 0x14, 0xc1, 0x14, 0x04],  # 27
    [0x04, 0xc1, 0x11, 0x14, 0x01, 0x14],  # 28
    [0xc1, 0x14, 0x01, 0x14, 0x04, 0x04],  # 29
    [0x04, 0xc1, 0x11, 0x14, 0x04, 0x04],  # 30
    [0xc1, 0x14, 0x04, 0x04, 0x04, 0x04],  # 31
    [0xc4, 0x04, 0x04, 0x04, 0x04, 0x04],  # 32
]

_LEVEL_LUT = [
    0, 5, 9, 13, 17, 20, 23, 25, 27, 29, 31, 33, 35, 37, 39, 41, 42, 43,
    45, 46,
]

_VELOCITY_DATA = [
    0, 70, 86, 97, 106, 114, 121, 126, 132, 138, 142, 148, 152, 156, 160,
    163, 166, 170, 173, 174, 178, 181, 184, 186, 189, 190, 194, 196, 198,
    200, 202, 205, 206, 209, 211, 214, 216, 218, 220, 222, 224, 225, 227,
    229, 230, 232, 233, 235, 237, 238, 240, 241, 242, 243, 244, 246, 246,
    248, 249, 250, 251, 252, 253, 254,
]


def _scale_outlevel(outlevel: int) -> int:
    """DX7 outlevel scaling: 0-19 → LUT, 20-99 → 28+val."""
    return 28 + outlevel if outlevel >= 20 else _LEVEL_LUT[outlevel]


def _scale_velocity(velocity: int, sensitivity: int) -> int:
    vel_value = _VELOCITY_DATA[max(0, min(127, velocity)) >> 1] - 239
    return ((sensitivity * vel_value + 7) >> 3) << 4


def _scale_rate(midinote: int, sensitivity: int) -> int:
    x = min(31, max(0, midinote // 3 - 7))
    return (sensitivity * x) >> 3


_EXP_SCALE_DATA = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 14, 16, 19, 23, 27, 33, 39, 47, 56,
    66, 80, 94, 110, 126, 142, 158, 174, 190, 206, 222, 238, 250,
]


def _scale_curve(group: int, depth: int, curve: int) -> int:
    if curve == 0 or curve == 3:
        scale = (group * depth * 329) >> 12
    else:
        raw_exp = _EXP_SCALE_DATA[min(group, len(_EXP_SCALE_DATA) - 1)]
        scale = (raw_exp * depth * 329) >> 15
    return -scale if curve < 2 else scale


def _scale_level(midinote: int, break_pt: int, left_depth: int,
                 right_depth: int, left_curve: int, right_curve: int) -> int:
    offset = midinote - break_pt - 17
    if offset >= 0:
        return _scale_curve(offset // 3, right_depth, right_curve)
    else:
        return _scale_curve((-offset) // 3, left_depth, left_curve)


# msfa coarsemul table (Q24, 31 entries)
# Maps coarse (0-31) to octave offset from basic pitch
_COARSE_MUL = [
    -16777216, 0, 16777216, 26591258, 33554432, 38955489, 43368474, 47099600,
    50331648, 53182516, 55732705, 58039632, 60145690, 62083076, 63876816,
    65546747, 67108864, 68576247, 69959732, 71268397, 72509921, 73690858,
    74816848, 75892776, 76922906, 77910978, 78860292, 79773775, 80654032,
    81503396, 82323963, 83117622
]
# FM-1 uses direct ratio: FreqCoarse=16 -> ratio 16.0, while DX7 ROM
# coarsemul[16]=65546747 gives ratio 15.0. Fixed by using Q24(log2(16)) = 67108864.


def _osc_freq_hz(midinote: int, mode: int, coarse: int, fine: int,
                 detune: int, transpose: int = 24) -> float:
    """Operator frequency in Hz.

    FM-1 hardware conventions (experimentally verified):
      - effective note = midinote + transpose - 24  (transpose center=24 → C4)
      - base_freq = 440 * 2^((effective_note - 69)/12)
      - FreqCoarse 0-31: direct integer ratio (0=0.5x, 1=1x, n=nx)
      - FreqFine 0-99: LINEAR frequency shift (0=unison, 99=+99%)
        ratio = (100 + fine) / 100
        (≠DX7 ±50 cents, ≠exponential octave — empirically verified 2026-07-06)
      - detune -7..+7 cents.

    Fixed mode:
      - frequency = coarse*100 + fine (Hz).
    """
    if mode == 0:  # Ratio mode
        effective_note = midinote + transpose - 24
        base_freq = 440.0 * (2.0 ** ((effective_note - 69) / 12.0))
        coarse_octaves = _COARSE_MUL[coarse & 31] / (1 << 24)
        # FM-1 FreqFine: linear, ratio = (100 + fine) / 100
        fine_ratio = (100.0 + fine) / 100.0
        detune_ratio = 2.0 ** (detune / 1200.0)
        return base_freq * (2.0 ** coarse_octaves) * fine_ratio * detune_ratio
    else:  # Fixed mode
        return float(coarse * 100 + fine)


class _Env:
    """DX7 4-stage envelope — integer-level model.

    Models the EG in integer level space (0-99) with a nonlinear LUT
    mapping to amplitude. This correctly handles both falling and rising
    decay segments, because the rate operates on integer levels, not on
    amplitude directly.

    The HW EG moves through integer levels at a constant rate (levels/ms).
    The LEVEL_TABLE maps integer levels to amplitudes nonlinearly.
    For exponential LUT regions, this gives constant dB/ms.
    For the flat LUT region (L<30), the amplitude changes slowly.

    Attack: power-law with pedestal in amplitude space.
    Decay1/Decay2/Release: linear in integer-level space.
    """

    def __init__(self):
        self.rates = [0] * 4
        self.levels = [0] * 4
        self.outlevel = 0
        self.rate_scaling = 0
        self.sr = 44100
        self.ix = 0
        self.level = 0.0       # current amplitude
        self.target = 0.0      # target amplitude
        self.rising = True
        # Integer-level EG state
        self._int_level = 0.0      # current integer level (float for sub-integer precision)
        self._int_target = 0.0     # target integer level
        self._int_rate = 0.0       # integer levels per sample
        self._rising_ratio = 6.0   # rising rate multiplier (set by _setup_decay_segment)
        self._rising_power = 1.0   # power-law shaping for rising (1.0 = linear)
        self._rising_start_level = 0.0  # level at start of rising segment
        self._rising_start_sample = 0   # sample counter within rising segment
        self.attack_samples = 0
        self.attack_rise_ms = 0.0
        self.attack_power = 1.0
        self.attack_delay_ms = 0.0

    def init(self, rates: list[int], levels: list[int], outlevel: int,
             rate_scaling: int, sr: int = 44100) -> None:
        self.rates = rates[:]
        self.levels = levels[:]
        self.outlevel = outlevel
        self.rate_scaling = rate_scaling
        self.sr = sr
        self.ix = 0
        self.level = 0.0
        self._int_level = 0.0
        self._advance(0)

    def note_off(self) -> None:
        """Trigger release phase — preserve current level, decay to L4."""
        if self.ix < 3:
            self._advance(3)
        elif self.ix == 4:
            self.ix = 3
            self._setup_decay_segment(3)
        # If ix == 3 already, release is already active

    def _level_to_amp(self, level_param: float) -> float:
        """Level (0-99) -> amplitude via exponential fit.

        Uses the closed-form exponential fit: amp = 0.138208 * 10^((L-99)*0.03508)
        This is equivalent to LEVEL_TABLE in the well-measured range (L>=30)
        but correctly extrapolates the low-level region (L<25) where the raw
        measured LEVEL_TABLE was contaminated by the noise floor.
        """
        clamped = max(0.0, min(99.0, level_param))
        amp = get_level_amplitude(clamped)
        return amp * (self.outlevel / 127.0)

    def _setup_decay_segment(self, newix: int) -> None:
        """Set up a decay/release segment in integer-level space.

        The rate (levels/sample) is derived from the dB-slope calibration.
        Since dB/step is approximately constant (0.70 dB/level for the
        exponential part of LEVEL_TABLE), we compute:
          levels_per_ms = |slope_db_per_ms| / dB_per_level_step
        where dB_per_level_step ≈ 0.70 (from LEVEL_TABLE fit).
        """
        rate_raw = self.rates[newix]
        if newix == 1:
            half_life_ms = interpolate_table(rate_raw, R2_TIME_TABLE)
        elif newix == 2:
            half_life_ms = interpolate_table(rate_raw, R3_TIME_TABLE)
        else:
            half_life_ms = interpolate_table(rate_raw, R4_TIME_TABLE)

        # Convert half-life to integer-level rate.
        # For exponential level-to-amp mapping: one half-life (6.02 dB amplitude)
        # corresponds to 6.02 / 0.7434 = 8.1 level steps.
        # So levels_per_ms = 8.1 / half_life_ms
        dB_per_half_life = 6.0206
        dB_per_level_step = DB_PER_LEVEL_STEP  # 0.7434, from exponential fit
        steps_per_half_life = dB_per_half_life / dB_per_level_step
        levels_per_ms = steps_per_half_life / half_life_ms
        self._int_rate = levels_per_ms * 1000.0 / self.sr  # levels per sample

        # Rising segments (L_target > L_current) use a faster rate than falling.
        # HW measurements show the ratio is rate-dependent.
        # Measured data (from scripts/calibrate_rising_decay.py):
        #   R=25: 6.95, R=27: 7.19, R=30: 6.88, R=35: 6.73,
        #   R=40: 6.63, R=45: 6.64, R=50: 6.23, R=55: 5.75, R=60: 5.45
        # Use measured data with linear interpolation for rates in [25, 60].
        _RISING_RATIO_TABLE = [
            (25, 6.95), (27, 7.19), (30, 6.88), (35, 6.73),
            (40, 6.63), (45, 6.64), (50, 6.23), (55, 5.75), (60, 5.45),
        ]
        if rate_raw <= _RISING_RATIO_TABLE[0][0]:
            self._rising_ratio = _RISING_RATIO_TABLE[0][1]
        elif rate_raw >= _RISING_RATIO_TABLE[-1][0]:
            self._rising_ratio = _RISING_RATIO_TABLE[-1][1]
        else:
            for i in range(len(_RISING_RATIO_TABLE) - 1):
                r0, v0 = _RISING_RATIO_TABLE[i]
                r1, v1 = _RISING_RATIO_TABLE[i + 1]
                if r0 <= rate_raw <= r1:
                    t = (rate_raw - r0) / (r1 - r0)
                    self._rising_ratio = v0 + t * (v1 - v0)
                    break

        # Rising shape: power-law with power < 1 gives concave-down shape
        # (matches HW observation that rising segments start fast then slow down)
        # power=0.5 matches HW rising shape best for R3=27 test case
        self._rising_power = 0.5

        # Target level
        level_param = min(99, max(0, self.levels[newix]))
        self._int_target = float(level_param)
        if newix == 3 and level_param == 0:
            self._int_target = -1.0  # release to near-zero

        self.target = self._level_to_amp(self._int_target)
        self.rising = self._int_target > self._int_level

    def _advance(self, newix: int) -> None:
        self.ix = newix
        if newix >= 4:
            self._int_rate = 0.0
            return

        level_param = min(99, max(0, self.levels[newix]))
        self.target = self._level_to_amp(level_param)

        if newix == 0:
            # Attack — power-law with pedestal in amplitude space
            rise_ms = interpolate_table(self.rates[0], R1_ATTACK_TABLE)
            if self.rates[0] >= 99:
                rise_ms = 1.9
            self.attack_rise_ms = max(rise_ms, 0.01)
            self.attack_power = 1.32
            self.attack_delay_ms = ATTACK_DELAY_MS
            self.attack_samples = 0
            self._int_rate = 0.0
        else:
            # Decay/release: integer-level linear movement
            self._setup_decay_segment(newix)
            self._rising_start_level = 0.0
            self._rising_start_sample = 0

    def getsample(self) -> float:
        if self.ix >= 4:
            return self.level
        if self.rising:
            if self.ix == 0:
                # Attack phase: power-law with pedestal
                self.attack_samples += 1
                t_ms = self.attack_samples / self.sr * 1000.0
                if t_ms <= self.attack_delay_ms:
                    self.level = 0.0
                else:
                    dt_ms = t_ms - self.attack_delay_ms
                    progress = dt_ms / self.attack_rise_ms
                    if progress >= 1.0:
                        self.level = self.target
                        self._int_level = float(self.levels[0])
                        self._advance(self.ix + 1)
                    else:
                        self.level = self.target * (0.95 * (progress ** self.attack_power) + 0.036)
                        # Update int_level to track amplitude for smooth decay handoff
                        self._int_level = self.levels[0] * progress
            else:
                # Rising decay in integer-level space.
                # HW measurements show rising segments use a rate-dependent
                # multiplier (fitted from R=25-60 calibration data).
                # This is a property of the DX7 EG implementation.
                # Use power-law shaping: level(t) = start + range * (t/T)^power
                # where power < 1 gives concave-down shape (matches HW).
                if self._rising_start_sample == 0:
                    self._rising_start_level = self._int_level
                self._rising_start_sample += 1
                total_levels = self._int_target - self._rising_start_level
                if total_levels <= 0.001:
                    self._int_level = self._int_target
                    self.level = self.target
                    if self.ix == 2:
                        self.ix = 4  # sustain
                    else:
                        self._advance(self.ix + 1)
                else:
                    # Linear progress: how far we'd be with linear rising
                    linear_progress = self._rising_start_sample * self._int_rate * self._rising_ratio
                    if linear_progress >= total_levels:
                        self._int_level = self._int_target
                        self.level = self.target
                        if self.ix == 2:
                            self.ix = 4  # sustain
                        else:
                            self._advance(self.ix + 1)
                    else:
                        # Apply power-law shaping
                        t = linear_progress / total_levels  # 0 to 1
                        shaped_t = t ** self._rising_power
                        self._int_level = self._rising_start_level + total_levels * shaped_t
                        self.level = self._level_to_amp(self._int_level)
        else:
            # Falling decay in integer-level space
            self._int_level -= self._int_rate
            if self._int_level <= self._int_target:
                self._int_level = self._int_target
                self.level = self.target
                if self.ix == 2:
                    self.ix = 4  # sustain
                else:
                    self._advance(self.ix + 1)
            else:
                self.level = self._level_to_amp(self._int_level)
        return self.level


class DX7Synth:
    """DX7 FM synthesizer – clean floating-point implementation.

    Based on msfa/dexed algorithm.  Renders a single note for a given
    156-byte voice buffer.
    """

    def __init__(self, voice: bytearray):
        self.voice = bytearray(voice)

    def render(self, midinote: int = 60, velocity: int = 100,
               duration: float = 2.0, sr: int = 44100,
               output_gain: float = 1.0,
               note_off_time: float | None = None) -> np.ndarray:
        total = int(sr * duration)
        output = np.zeros(total, dtype=np.float64)
        note_off_sample = int(sr * note_off_time) if note_off_time is not None else None
        note_off_triggered = False

        algo = self.voice[134] & 0x1F
        feedback = self.voice[135] & 0x07
        fb_shift = 8 - feedback if feedback != 0 else 16
        transpose = self.voice[144] & 0x7F  # 0-48, default 24

        # LFO setup
        lfo = LFO(sr=sr)
        lfo.configure(
            rate=self.voice[137] & 0x7F,
            delay=self.voice[138] & 0x7F,
            waveform=self.voice[142] & 0x07,
            sync=bool(self.voice[143] & 0x01),
        )
        lfo.keydown()

        # Pitch Envelope setup
        pitch_env = PitchEnvelope(sr=sr)
        pe_rates = [self.voice[i] & 0x7F for i in range(126, 130)]
        pe_levels = [self.voice[i] & 0x7F for i in range(130, 134)]
        pitch_env.configure(pe_rates, pe_levels)
        pitch_env.keydown(True)

        # Modulation matrix
        pms = self.voice[141] & 0x07  # global pitch mod sensitivity
        ams_per_op = []
        for dx7_op in range(6):
            base = _OP_BASE[dx7_op + 1]
            ams_per_op.append(self.voice[base + 14] & 0x03)
        mod_matrix = ModulationMatrix(
            pmd=self.voice[139] & 0x7F,
            amd=self.voice[140] & 0x7F,
            pms=[pms] * 6,
            ams=ams_per_op,
        )

        # Algorithm spec
        algo_spec = ALGORITHMS_SPEC[algo - 1] if 1 <= algo <= 32 else ALGORITHMS_SPEC[18]

        # Parse operators (ops[0]=DX7 OP6 … ops[5]=DX7 OP1)
        ops = []
        for dx7_op in range(5, -1, -1):  # DX7 OP6 first, OP1 last
            base = _OP_BASE[dx7_op + 1]
            rates = [self.voice[base + i] for i in range(4)]
            levels = [self.voice[base + 4 + i] for i in range(4)]
            outlevel_raw = self.voice[base + 16]
            if outlevel_raw == 0:
                # Out Level=0 → operator is silent, skip entirely
                ops.append({
                    "env": _Env(),
                    "phase_inc_base": 0.0,
                    "phase_inc": 0.0,
                    "phase": 0.0,
                    "outlevel": 0,
                    "dx7_op": dx7_op + 1,
                    "op_idx": dx7_op,
                    "silent": True,
                })
                continue
            outlevel = _scale_outlevel(outlevel_raw)
            outlevel = outlevel + _scale_velocity(velocity, self.voice[base + 15])
            level_scaling = _scale_level(
                midinote,
                self.voice[base + 8], self.voice[base + 9],
                self.voice[base + 10],
                self.voice[base + 11] & 0x03, self.voice[base + 12] & 0x03,
            )
            outlevel = max(0, min(127, outlevel + level_scaling))

            mode = self.voice[base + 17] & 0x01
            coarse = self.voice[base + 18] & 0x1F
            fine = self.voice[base + 19] & 0x7F
            detune_raw = self.voice[base + 13] & 0x0F
            detune = detune_raw - 7  # stored 0-14, actual -7..+7
            # Apply transpose: effective midinote = midinote + transpose - 24
            effective_midinote = midinote  # transpose applied inside _osc_freq_hz
            freq_hz = _osc_freq_hz(midinote, mode, coarse, fine, detune, transpose)
            phase_inc = freq_hz / sr  # normalized phase increment per sample

            rate_scaling = _scale_rate(midinote, self.voice[base + 20] & 0x07)

            env = _Env()
            env.init(rates, levels, outlevel, rate_scaling, sr)

            ops.append({
                "env": env,
                "phase_inc_base": phase_inc,
                "phase_inc": phase_inc,
                "phase": 0.0,
                "outlevel": outlevel,
                "dx7_op": dx7_op + 1,
                "op_idx": dx7_op,
            })

        fb_buf = [0.0, 0.0]  # feedback buffer (float)

        # Render
        for blk_start in range(0, total, 64):
            blk_end = min(blk_start + 64, total)
            blk_len = blk_end - blk_start

            # Trigger note-off at the specified sample
            if note_off_sample is not None and not note_off_triggered:
                if blk_start >= note_off_sample:
                    for op in ops:
                        op["env"].note_off()
                    pitch_env.note_off()
                    note_off_triggered = True

            # LFO
            lfo_block = lfo.render(blk_len)
            lfo_val = lfo_block[-1] if blk_len > 0 else 0.0
            lfo_delay = min(1.0, getattr(lfo, '_delay_state', (1 << 32) - 1) / (1 << 32))

            # Pitch EG
            pitch_mod_val = pitch_env.getsample()  # Q19

            # Compute global modulations
            pitch_mod = mod_matrix.compute_pitch_mod(lfo_val, lfo_delay, pitch_mod_val)
            amp_mod = mod_matrix.compute_amp_mod(lfo_val, lfo_delay)

            # Apply to each operator
            for op_idx in range(6):
                op = ops[op_idx]
                phase_inc, gain_scale = mod_matrix.apply_to_operator(
                    op_idx, op["phase_inc_base"], pitch_mod, amp_mod
                )
                op["phase_inc"] = phase_inc
                op["gain_scale"] = gain_scale

            # Algorithm routing (using generic AlgorithmSpec)
            bus1 = np.zeros(blk_len, dtype=np.float64)
            bus2 = np.zeros(blk_len, dtype=np.float64)
            # Determine which buses have modulators writing to them
            has_bus = [False, False, False]
            for route in algo_spec.ops:
                if route.outbus > 0 and not route.add:
                    has_bus[route.outbus] = True

            # Topological order: feedback → modulators → carriers (no duplicates)
            feedback_ops = [i for i, r in enumerate(algo_spec.ops) if r.feedback]
            modulator_ops = [i for i, r in enumerate(algo_spec.ops)
                             if not r.feedback and r.outbus > 0 and not r.add]
            carrier_ops = [i for i, r in enumerate(algo_spec.ops)
                           if r.outbus == 0 and r.add and i not in feedback_ops]
            op_order = feedback_ops + modulator_ops + carrier_ops

            for op_idx in op_order:
                route = algo_spec.ops[op_idx]
                op = ops[op_idx]
                add = route.add
                inbus = route.inbus
                outbus = route.outbus

                # Select output pointer
                if outbus == 0:
                    outptr = output[blk_start:blk_end]
                elif outbus == 1:
                    outptr = bus1
                else:
                    outptr = bus2

                if not has_bus[outbus] and outbus != 0:
                    add = False

                # Skip silent operators (Out Level=0)
                if op.get("silent", False):
                    continue

                # Pre-compute envelope levels for this block (one per sample)
                env_block = np.zeros(blk_len, dtype=np.float64)
                for i in range(blk_len):
                    env_block[i] = op["env"].getsample()
                is_modulator = (outbus != 0)

                gain_scale = op.get("gain_scale", 1.0)

                if gain_scale != 1.0:
                    if outbus != 0:
                        gain = lambda el: (el / (2.0 * math.pi)) * gain_scale
                    else:
                        gain = lambda el: el * gain_scale
                else:
                    if outbus != 0:
                        gain = lambda el: el / (2.0 * math.pi)
                    else:
                        gain = lambda el: el

                phase = op["phase"]
                phase_inc = op["phase_inc"]

                if inbus == 0 or not has_bus[inbus]:
                    if route.feedback and fb_shift < 16:
                        # Feedback operator
                        y0, y1 = fb_buf
                        for i in range(blk_len):
                            scaled_fb = (y0 + y1) / (2 ** (fb_shift + 1))
                            y0 = y1
                            val = math.sin(2.0 * math.pi * (phase + scaled_fb)) * gain(env_block[i])
                            if add:
                                outptr[i] += val
                            else:
                                outptr[i] = val
                            y1 = val
                            phase += phase_inc
                        fb_buf[0] = y0
                        fb_buf[1] = y1
                    else:
                        # Pure operator (no input)
                        for i in range(blk_len):
                            val = math.sin(2.0 * math.pi * phase) * gain(env_block[i])
                            if add:
                                outptr[i] += val
                            else:
                                outptr[i] = val
                            phase += phase_inc
                else:
                    # FM operator (reads from bus)
                    inptr = bus1 if inbus == 1 else bus2
                    for i in range(blk_len):
                        val = math.sin(2.0 * math.pi * (phase + inptr[i])) * gain(env_block[i])
                        if add:
                            outptr[i] += val
                        else:
                            outptr[i] = val
                        phase += phase_inc

                op["phase"] = phase
                has_bus[outbus] = True

        return (output * output_gain).astype(np.float32)




def render_sim_min_max(voice_baseline: bytearray, param_number: int,
                       sr: int = 44100, duration: float = 2.0,
                       midinote: int = 60, velocity: int = 100
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render baseline, param=min, param=max using the Python DX7 synth."""
    meta = get_param_meta(param_number)
    base_val = voice_baseline[param_number]

    sim_base = DX7Synth(voice_baseline).render(midinote, velocity, duration, sr)

    voice_min = bytearray(voice_baseline)
    set_voice_param(voice_min, param_number, meta["min"])
    sim_min = DX7Synth(voice_min).render(midinote, velocity, duration, sr)

    voice_max = bytearray(voice_baseline)
    set_voice_param(voice_max, param_number, meta["max"])
    sim_max = DX7Synth(voice_max).render(midinote, velocity, duration, sr)

    return sim_base, sim_min, sim_max


# ---------------------------------------------------------------------------
# 4.  Automated test runner
# ---------------------------------------------------------------------------

TEST_NOTE = 60  # C4
ATTACK_DUR = 0.2
SUSTAIN_DUR = 0.5
RELEASE_DUR = 0.3
SETTLE_TIME = 0.5

# Latency (MIDI tx + FM-1 internal) from note-on to envelope onset.
# This is a MIDI transmission artifact, NOT an FM-1 engine property.
# Do NOT model it in the simulator — handle alignment in the comparison instead.
ATTACK_DELAY_MS = 0.0



def _record_note_burst(midi: MidiPort, cap: AudioCapture, note: int = TEST_NOTE,
                       velocity: int = 100) -> np.ndarray:
    midi.send_cc(64, 0)
    try:
        cap.start()
        time.sleep(0.05)
        midi.send_note_on(note, velocity=velocity)
        time.sleep(ATTACK_DUR + SUSTAIN_DUR)
        midi.send_note_off(note)
        time.sleep(RELEASE_DUR)
        return cap.stop()
    except BaseException:
        midi.send_note_off(note)
        raise


def run_sysex_param_test(yaml_path: str = "001 PIANO 1.yaml",
                         from_param: int = 0,
                         to_param: int = 155,
                         record_dir: str = "recordings/sysex_params/",
                         midi_device: Optional[str] = None,
                         audio_device: Optional[int] = None,
                         use_sim: bool = True,
                         sr: int = 44100) -> None:
    """全自动批量测试所有 DX7 SysEX 参数。

    对每个 param_number:
      1. send_pc(0) → 加载 baseline preset
      2. 录 baseline_wav
      3. send_dx7_param(n, min_val) → 录 min_wav
      4. send_dx7_param(n, max_val) → 录 max_wav
      5. send_pc(0) → 重置
      6. 频谱分析 + 模拟器对比
      7. 写入 CSV

    全程无人值守，跑完后输出 summary。
    """
    import yaml

    os.makedirs(record_dir, exist_ok=True)

    with open(yaml_path, "r", encoding="utf-8") as fh:
        yaml_data = yaml.safe_load(fh)
    voice_baseline = yaml_to_voice(yaml_data)

    midi = MidiPort(channel=1)
    midi.open_output(midi_device)

    fm1_in, _ = find_fm1_audio()
    audio_dev = audio_device if audio_device is not None else (fm1_in.index if fm1_in else None)

    cap = AudioCapture(device_index=audio_dev, sample_rate=sr, channels=2,
                       output_path=f"{record_dir}param_baseline.wav")

    csv_path = "results/sysex_params_automated.csv"
    fields = [
        "param_number", "param_name", "screen_op", "algo_role",
        "min_val", "max_val",
        "baseline_wav", "min_wav", "max_wav",
        "min_changed", "max_changed",
        "min_cosine", "max_cosine", "min_rms", "max_rms",
        "sim_min_changed", "sim_max_changed",
        "sim_concordance",  # +1: both agree, -1: disagree, 0: sim inconclusive
        "uncertain", "notes",
    ]
    store = ResultStore(csv_path, fields, mode="w")

    click.echo(f"=== Automated SysEX param test: {from_param} → {to_param} ===")
    click.echo(f"YAML baseline: {yaml_path}")
    click.echo(f"Use simulator: {use_sim}")
    click.echo(f"Recordings:   {record_dir}")
    click.echo(f"Results:       {csv_path}\n")

    uncertain_params: list[dict] = []
    no_effect_params: list[int] = []
    total = 0
    effective = 0

    try:
        params_to_test = [p for p in iter_all_params() if from_param <= p <= to_param]
        for param_number in params_to_test:
            meta = get_param_meta(param_number)
            total += 1

            # Filenames
            b_wav = f"{record_dir}p{param_number:03d}_{meta['name']}_baseline.wav"
            m_wav = f"{record_dir}p{param_number:03d}_{meta['name']}_min{meta['min']}.wav"
            x_wav = f"{record_dir}p{param_number:03d}_{meta['name']}_max{meta['max']}.wav"

            # Step 1: reset to baseline
            midi.send_pc(0)
            time.sleep(0.3)

            # Step 2: record baseline
            baseline = _record_note_burst(midi, cap, TEST_NOTE)
            cap.save(b_wav, frames=baseline)

            # Step 3: send min
            midi.send_dx7_param(param_number, meta["min"])
            time.sleep(SETTLE_TIME)
            after_min = _record_note_burst(midi, cap, TEST_NOTE)
            cap.save(m_wav, frames=after_min)

            # Step 4: send max
            midi.send_dx7_param(param_number, meta["max"])
            time.sleep(SETTLE_TIME)
            after_max = _record_note_burst(midi, cap, TEST_NOTE)
            cap.save(x_wav, frames=after_max)

            # Step 5: reset
            midi.send_pc(0)
            time.sleep(0.3)

            # Step 6: spectral analysis
            diff_min = spectral_diff(baseline, after_min, sr)
            diff_max = spectral_diff(baseline, after_max, sr)

            min_changed = bool(diff_min["changed"])
            max_changed = bool(diff_max["changed"])

            row = {
                "param_number": param_number,
                "param_name": meta["name"],
                "screen_op": meta["screen_op"],
                "algo_role": meta["role"],
                "min_val": meta["min"],
                "max_val": meta["max"],
                "baseline_wav": b_wav,
                "min_wav": m_wav,
                "max_wav": x_wav,
                "min_changed": "YES" if min_changed else "NO",
                "max_changed": "YES" if max_changed else "NO",
                "min_cosine": f"{diff_min['cosine']:.4f}",
                "max_cosine": f"{diff_max['cosine']:.4f}",
                "min_rms": f"{diff_min['rms_ratio']:.4f}",
                "max_rms": f"{diff_max['rms_ratio']:.4f}",
                "sim_min_changed": "",
                "sim_max_changed": "",
                "sim_concordance": "",
                "uncertain": "",
                "notes": "",
            }

            # Step 7: simulator comparison
            sim_concordance = 0
            if use_sim:
                try:
                    sim_base, sim_min, sim_max = render_sim_min_max(
                        voice_baseline, param_number, sr=sr, midinote=TEST_NOTE,
                    )
                    sim_diff_min = spectral_diff(
                        (sim_base * (1 << 24)).astype(np.int32).astype(np.float32),
                        (sim_min * (1 << 24)).astype(np.int32).astype(np.float32),
                        sr,
                    )
                    sim_diff_max = spectral_diff(
                        (sim_base * (1 << 24)).astype(np.int32).astype(np.float32),
                        (sim_max * (1 << 24)).astype(np.int32).astype(np.float32),
                        sr,
                    )
                    sim_min_changed = bool(sim_diff_min["changed"])
                    sim_max_changed = bool(sim_diff_max["changed"])
                    row["sim_min_changed"] = "YES" if sim_min_changed else "NO"
                    row["sim_max_changed"] = "YES" if sim_max_changed else "NO"

                    fm1_vec = (1 if min_changed else 0) + (2 if max_changed else 0)
                    sim_vec = (1 if sim_min_changed else 0) + (2 if sim_max_changed else 0)
                    if fm1_vec == sim_vec and (fm1_vec != 0):
                        sim_concordance = 1
                    elif fm1_vec != 0 and sim_vec != 0 and fm1_vec != sim_vec:
                        sim_concordance = -1
                    row["sim_concordance"] = str(sim_concordance)
                except Exception as e:
                    row["notes"] = f"sim_error: {e}"

            # Determine if uncertain
            is_uncertain = False
            notes = row["notes"]

            if min_changed or max_changed:
                effective += 1
            else:
                no_effect_params.append(param_number)

            if use_sim and sim_concordance == -1:
                is_uncertain = True
                notes = (notes + "; " if notes else "") + "FM1_sim disagreed"
            elif use_sim and sim_concordance == 0 and (min_changed or max_changed):
                is_uncertain = True
                notes = (notes + "; " if notes else "") + "FM1 changed but sim did not"

            if is_uncertain:
                row["uncertain"] = "YES"
                uncertain_params.append(row)

            row["notes"] = notes
            store.write(row)

            if total % 10 == 0 or total == len(params_to_test):
                click.echo(
                    f"  [{total}/{len(params_to_test)}] "
                    f"p{param_number:03d} {meta['name']:20s} "
                    f"min={'Y' if min_changed else 'N'} "
                    f"max={'Y' if max_changed else 'N'} "
                    f"sim_concordance={sim_concordance}"
                )

    finally:
        store.close()
        midi.close()

    click.echo(f"\n=== Summary ===")
    click.echo(f"Total params tested: {total}")
    click.echo(f"Params with spectral change: {effective}")
    click.echo(f"Params with NO detectable change: {len(no_effect_params)}")
    if no_effect_params:
        click.echo(f"  No-effect params: {no_effect_params[:20]}{'...' if len(no_effect_params)>20 else ''}")
    click.echo(f"Uncertain (needs review): {len(uncertain_params)}")
    if uncertain_params:
        for u in uncertain_params[:20]:
            click.echo(
                f"  p{u['param_number']:03d} {u['param_name']}: "
                f"FM1(min={u['min_changed']}, max={u['max_changed']}) vs "
                f"sim(min={u['sim_min_changed']}, max={u['sim_max_changed']})"
            )
    click.echo(f"\nResults saved to {csv_path}")


# ---------------------------------------------------------------------------
# 5.  CLI command
# ---------------------------------------------------------------------------

@click.command("params")
@click.option("--yaml", "yaml_path", default="001 PIANO 1.yaml",
              show_default=True, help="Baseline YAML voice file")
@click.option("--from-param", default=0, show_default=True, type=int,
              help="Start from this DX7 param number")
@click.option("--to-param", default=155, show_default=True, type=int,
              help="End at this DX7 param number")
@click.option("--no-sim", is_flag=True, help="Disable simulator comparison")
@click.option("--record-dir", default="recordings/sysex_params/", show_default=True)
@click.option("--midi-device", "-m", default=None)
@click.option("--audio-device", "-a", default=None, type=int)
@click.option("--sr", default=44100, show_default=True, type=int)
def test_sysex_params_cmd(yaml_path: str, from_param: int, to_param: int,
                          no_sim: bool, record_dir: str,
                          midi_device: str | None, audio_device: int | None,
                          sr: int):
    """阶段三增强：全自动 SysEX 参数验证（含 FM 模拟器对照）。"""
    run_sysex_param_test(
        yaml_path=yaml_path,
        from_param=from_param,
        to_param=to_param,
        record_dir=record_dir,
        midi_device=midi_device,
        audio_device=audio_device,
        use_sim=not no_sim,
        sr=sr,
    )
