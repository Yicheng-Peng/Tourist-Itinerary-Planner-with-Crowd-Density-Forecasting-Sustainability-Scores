"""
Step 6.5: POI可持续性评分模块 - 终极版
修改：补充7个未识别POI的人工校正
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import re

# ==================== 配置 ====================
DATA_DIR = Path('result_data')
DATA_DIR.mkdir(exist_ok=True)

# 生态评分（基于POI类型）
ECO_SCORES = {
    '自然保护区': 100, '森林公园': 95, '国家公园': 95,
    '山岳': 90, '海滨': 90, '湖泊': 90, '海滩': 90, '湿地': 90,
    '植物园': 85, '动物园': 85, '公园': 80, '园林': 80,
    '博物馆': 85, '纪念馆': 80, '美术馆': 85, '展览馆': 80,
    '寺庙': 80, '古迹': 75, '历史': 75, '遗址': 75, '故居': 75,
    '古镇': 70, '古城': 70, '古街': 65, '街区': 65, '步行街': 60,
    '广场': 65, '塔': 70, '楼': 70, '阁': 70,
    '交通': 60, '索道': 60, '缆车': 60,
    '商业': 50, '购物': 45, '商场': 45,
    '游乐': 40, '乐园': 40, '主题公园': 50, '影视城': 45,
}

# 人工校正表（专门处理难识别的POI）
MANUAL_CORRECTIONS = {
    # 名称中包含这些词的，直接分类
    '小普陀': '寺庙',
    '普陀': '寺庙',
    '洪崖洞': '古街',
    '老门东': '古街',
    '宽窄巷子': '古街',
    '锦里': '古街',
    '田子坊': '古街',
    '南锣鼓巷': '古街',
    '西湖': '湖泊',
    '东湖': '湖泊',
    '玄武湖': '湖泊',
    '大明湖': '湖泊',
    '千岛湖': '湖泊',
    '外滩': '街区',
    '陆家嘴': '街区',
    '长城': '古迹',
    '故宫': '古迹',
    '颐和园': '园林',
    '天坛': '古迹',
    '兵马俑': '古迹',
    '莫高窟': '古迹',
    '鼓浪屿': '海滨',
    '日月潭': '湖泊',
    
    # 🆕 补充7个未识别的POI
    '中华门': '古迹',
    '瓮城': '古迹',
    '民族村': '古镇',
    '恭王府': '历史',
    '淇澳岛': '海滨',
    '天下第一泉': '公园',
    '趵突泉': '公园',
    '越秀': '公园',
    '二沙岛': '公园',
}

# 关键词映射（优先级从高到低）
CATEGORY_KEYWORDS = {
    # 优先级1: 自然景观（最高生态价值）
    '自然保护区': ['自然保护区', '自然保护'],
    '森林公园': ['森林公园', '国家森林'],
    '国家公园': ['国家公园'],
    '湿地': ['湿地公园', '湿地'],
    
    # 优先级2: 山水景观
    '山岳': ['山', '峰', '岭', '岩', '峡谷', '丹霞', '喀斯特'],
    '海滨': ['海', '海滨', '海湾', '海滩', '沙滩', '滨海', '海岸'],
    '湖泊': ['湖', '水库', '潭'],
    
    # 优先级3: 动植物园
    '植物园': ['植物园', '花园', '花卉'],
    '动物园': ['动物园', '野生动物', '海洋馆', '水族馆', '海洋世界'],
    
    # 优先级4: 公园园林
    '公园': ['公园', '园林', '生态园'],
    
    # 优先级5: 文化场馆
    '博物馆': ['博物馆', '博物院'],
    '纪念馆': ['纪念馆', '纪念碑', '革命', '烈士陵园'],
    '美术馆': ['美术馆', '艺术馆', '画廊'],
    '展览馆': ['展览馆', '科技馆', '规划馆'],
    
    # 优先级6: 宗教建筑
    '寺庙': ['寺', '庙', '观', '宫', '院', '禅', '佛', '道观', '清真寺', '教堂'],
    
    # 优先级7: 历史遗迹
    '古迹': ['古迹', '遗址', '遗迹', '石窟', '墓', '陵', '城门', '城墙'],
    '历史': ['历史', '故居', '旧址', '会址', '王府'],
    '古镇': ['古镇', '古村', '古寨', '民族村'],
    '古城': ['古城', '城墙', '城楼'],
    
    # 优先级8: 街区广场
    '古街': ['古街', '老街', '巷', '里弄'],
    '街区': ['街区', '步行街', '商业街', '风情街', '美食街'],
    '广场': ['广场'],
    
    # 优先级9: 建筑
    '塔': ['塔'],
    '楼': ['楼', '阁'],
    
    # 优先级10: 交通景点
    '索道': ['索道', '缆车', '玻璃栈道'],
    '交通': ['火车站', '机场'],
    
    # 优先级11: 商业娱乐
    '游乐': ['游乐园', '乐园', '欢乐谷', '迪士尼', '方特', '欢乐世界'],
    '影视城': ['影视城', '影视基地'],
    '商业': ['商业', '购物中心', '奥特莱斯'],
}

# 组合关键词（需要同时满足）
COMBINED_KEYWORDS = {
    '森林公园': [('森林', '公园')],
    '海洋馆': [('海洋', '馆')],
    '野生动物园': [('野生', '动物')],
    '湿地公园': [('湿地', '公园')],
}

# ==================== 核心函数 ====================
def extract_category_from_text(text, poi_name=''):
    """
    从文本中提取类别 - 终极版
    
    优先级：
    1. 人工校正表（最高优先级）
    2. 组合关键词匹配
    3. 单个关键词匹配
    4. 降级推断
    """
    if pd.isna(text) and not poi_name:
        return None
    
    # 合并text和poi_name
    combined_text = f"{text} {poi_name}".strip()
    if not combined_text:
        return None
    
    # 1️⃣ 人工校正表（最高优先级）
    for keyword, category in MANUAL_CORRECTIONS.items():
        if keyword in combined_text:
            return category
    
    # 2️⃣ 组合关键词匹配
    for category, keyword_pairs in COMBINED_KEYWORDS.items():
        for pair in keyword_pairs:
            if all(kw in combined_text for kw in pair):
                return category
    
    # 3️⃣ 单个关键词匹配（按优先级）
    for category, keywords in CATEGORY_KEYWORDS.items():
        for keyword in keywords:
            if keyword in combined_text:
                return category
    
    # 4️⃣ 降级推断（基于文本特征）
    # 如果包含"风景区"但没匹配到，可能是山岳
    if '风景' in combined_text or '景区' in combined_text:
        if any(char in combined_text for char in '山峰岭岩'):
            return '山岳'
        elif any(word in combined_text for word in ['水', '江', '河']):
            return '湖泊'
        else:
            return '公园'  # 默认归为公园
    
    # 如果包含"园"可能是公园
    if '园' in combined_text and '动物' not in combined_text and '植物' not in combined_text:
        return '公园'
    
    return None

def assign_eco_scores(poi_df):
    """
    为POI分配生态评分 - 终极版
    """
    
    # 1. 检查是否已有category列
    if 'category' in poi_df.columns and poi_df['category'].notna().any():
        print("  ✓ Using existing category column")
        has_category = True
    else:
        print("  ⚠️ No category column, extracting from poi_name and tags")
        has_category = False
        poi_df['category'] = None
    
    # 2. 提取category
    if not has_category:
        for idx, row in poi_df.iterrows():
            if pd.notna(row.get('category')):
                continue
            
            # 从poi_name和tags提取
            poi_name = str(row.get('poi_name', ''))
            tags = str(row.get('tags', ''))
            
            category = extract_category_from_text(tags, poi_name)
            
            if category:
                poi_df.at[idx, 'category'] = category
        
        # 统计提取成功率
        extracted = poi_df['category'].notna().sum()
        total = len(poi_df)
        print(f"  ✓ Extracted category for {extracted}/{total} POIs ({extracted/total*100:.1f}%)")
        
        # 显示未识别的POI
        unknown = poi_df[poi_df['category'].isna()]
        if len(unknown) > 0 and len(unknown) <= 10:
            print(f"\n  ⚠️ Unrecognized POIs:")
            for _, row in unknown.iterrows():
                print(f"    - {row.get('poi_name', 'N/A')}")
    
    # 3. 分配eco_score
    def get_eco_score(category, poi_name='', tags=''):
        if pd.isna(category):
            # 最后降级：从poi_name直接匹配分数
            combined = f"{poi_name} {tags}"
            for key, score in ECO_SCORES.items():
                if key in combined:
                    return score
            return 70  # 默认值
        
        category_str = str(category).strip()
        
        # 精确匹配
        if category_str in ECO_SCORES:
            return ECO_SCORES[category_str]
        
        # 模糊匹配
        for key, score in ECO_SCORES.items():
            if key in category_str or category_str in key:
                return score
        
        return 70
    
    poi_df['eco_score'] = poi_df.apply(
        lambda row: get_eco_score(
            row.get('category'), 
            row.get('poi_name', ''), 
            row.get('tags', '')
        ),
        axis=1
    )
    
    # 4. 质量检查
    print(f"\n  Quality Check:")
    print(f"    Category coverage: {poi_df['category'].notna().sum()}/{len(poi_df)} "
          f"({poi_df['category'].notna().sum()/len(poi_df)*100:.1f}%)")
    print(f"    Score range: {poi_df['eco_score'].min():.0f} - {poi_df['eco_score'].max():.0f}")
    print(f"    High-value POIs (≥80): {(poi_df['eco_score'] >= 80).sum()}")
    
    return poi_df

def haversine_distance(lat1, lon1, lat2, lon2):
    """计算两点间的距离 (km)"""
    R = 6371
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c

def calculate_itinerary_emissions(poi_coords, transport_mix=None):
    """计算行程的碳排放"""
    TRANSPORT_EMISSIONS = {
        'walking': 0.0, 'bicycle': 0.0, 'subway': 0.041,
        'bus': 0.089, 'taxi': 0.171, 'private_car': 0.192,
    }
    
    if transport_mix is None:
        transport_mix = {
            'walking': 0.2, 'bicycle': 0.1, 'bus': 0.3,
            'subway': 0.2, 'taxi': 0.1, 'private_car': 0.1,
        }
    
    total_distance = 0
    for i in range(len(poi_coords) - 1):
        lat1, lon1 = poi_coords[i]
        lat2, lon2 = poi_coords[i + 1]
        dist = haversine_distance(lat1, lon1, lat2, lon2)
        total_distance += dist
    
    total_emissions = 0
    transport_breakdown = {}
    
    for mode, proportion in transport_mix.items():
        mode_distance = total_distance * proportion
        mode_emissions = mode_distance * TRANSPORT_EMISSIONS[mode]
        total_emissions += mode_emissions
        transport_breakdown[mode] = {
            'distance_km': round(mode_distance, 2),
            'emissions_kg': round(mode_emissions, 3)
        }
    
    return {
        'total_distance_km': round(total_distance, 2),
        'total_emissions_kg': round(total_emissions, 3),
        'avg_distance_per_move': round(total_distance / max(len(poi_coords)-1, 1), 2),
        'transport_breakdown': transport_breakdown
    }

def calculate_sustainability_score(poi_df, emissions=None):
    """计算综合可持续性评分"""
    avg_eco = poi_df['eco_score'].mean()
    E = avg_eco / 100.0
    
    if emissions:
        total_co2 = emissions['total_emissions_kg']
        C = max(0, 1 - (total_co2 / 10.0))
    else:
        C = 0.8
    
    if emissions:
        avg_dist = emissions['avg_distance_per_move']
        D = max(0, 1 - (avg_dist / 20.0))
    else:
        D = 0.7
    
    S = (0.4 * E + 0.3 * C + 0.3 * D) * 100
    
    return {
        'sustainability_score': round(S, 1),
        'eco_score': round(E * 100, 2),
        'emissions_score': round(C * 100, 2),
        'compactness_score': round(D * 100, 2)
    }

# ==================== 主流程 ====================
def main():
    print("="*60)
    print("Step 6.5: Sustainability Scoring (ULTIMATE)")
    print("="*60)
    
    # 1. 加载POI数据
    print("\n[1/3] Loading POI data...")
    
    poi_df = None
    
    if (DATA_DIR / 'eligible_pois.csv').exists():
        try:
            poi_df = pd.read_csv(DATA_DIR / 'eligible_pois.csv')
            print(f"✓ Loaded {len(poi_df)} POIs from eligible_pois.csv")
            
            if (DATA_DIR / 'poi_dim.csv').exists():
                poi_dim = pd.read_csv(DATA_DIR / 'poi_dim.csv')
                
                if 'poi_id' in poi_df.columns and 'poi_id' in poi_dim.columns:
                    merge_cols = ['poi_id']
                    for col in ['poi_name', 'tags', 'lat', 'lon', 'city', 'province']:
                        if col not in poi_df.columns and col in poi_dim.columns:
                            merge_cols.append(col)
                    
                    if len(merge_cols) > 1:
                        poi_df = poi_df.merge(
                            poi_dim[merge_cols],
                            on='poi_id',
                            how='left'
                        )
                        print(f"  ✓ Enriched with {len(merge_cols)-1} columns from poi_dim.csv")
        except Exception as e:
            print(f"  ⚠️ Error: {e}")
            poi_df = None
    
    if poi_df is None and (DATA_DIR / 'poi_dim.csv').exists():
        try:
            poi_df = pd.read_csv(DATA_DIR / 'poi_dim.csv')
            print(f"✓ Loaded {len(poi_df)} POIs from poi_dim.csv")
        except Exception as e:
            print(f"  ⚠️ Error: {e}")
    
    if poi_df is None:
        raise FileNotFoundError("Cannot find poi data")
    
    # 2. 分配生态评分
    print("\n[2/3] Assigning eco scores (ULTIMATE)...")
    poi_df = assign_eco_scores(poi_df)
    
    print(f"\nEco Score Distribution:")
    print(f"  Mean: {poi_df['eco_score'].mean():.1f}")
    print(f"  Median: {poi_df['eco_score'].median():.1f}")
    print(f"  Range: {poi_df['eco_score'].min():.0f} - {poi_df['eco_score'].max():.0f}")
    print(f"  Std Dev: {poi_df['eco_score'].std():.1f}")
    
    if 'category' in poi_df.columns and poi_df['category'].notna().any():
        print(f"\nTop Categories by Eco Score:")
        cat_scores = poi_df[poi_df['category'].notna()].groupby('category')['eco_score'].agg(['mean', 'count'])
        cat_scores = cat_scores.sort_values('mean', ascending=False)
        for cat, row in cat_scores.head(10).iterrows():
            print(f"  {cat}: {row['mean']:.1f} (n={int(row['count'])})")
    
    # 3. 保存结果
    print("\n[3/3] Saving results...")
    output_file = DATA_DIR / 'pois_with_sustainability.csv'
    poi_df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"✓ Saved to {output_file}")
    
    # 示例行程分析
    if 'lat' in poi_df.columns and 'lon' in poi_df.columns:
        print("\n" + "="*60)
        print("Sample Itinerary Analysis")
        print("="*60)
        
        sample_pois = poi_df[poi_df['lat'].notna() & poi_df['lon'].notna()].head(5)
        
        if len(sample_pois) >= 2:
            print("\nItinerary POIs:")
            for i, row in sample_pois.iterrows():
                poi_name = row.get('poi_name', row.get('poi_id', f'POI_{i}'))
                eco = row['eco_score']
                cat = row.get('category', 'Unknown')
                print(f"  {i+1}. {poi_name} [{cat}] (Eco: {eco:.0f})")
            
            coords = list(zip(sample_pois['lat'], sample_pois['lon']))
            emissions = calculate_itinerary_emissions(coords)
            sustainability = calculate_sustainability_score(sample_pois, emissions)
            
            print("\n" + "="*60)
            print(f"Sustainability Score: {sustainability['sustainability_score']}/100")
            
            if sustainability['sustainability_score'] >= 80:
                level = "Excellent ⭐⭐⭐"
            elif sustainability['sustainability_score'] >= 60:
                level = "Good ⭐⭐"
            elif sustainability['sustainability_score'] >= 40:
                level = "Fair ⭐"
            else:
                level = "Poor"
            
            print(f"Level: {level}")
            print("="*60)
            
            print(f"\nScore Breakdown:")
            print(f"  Eco:         {sustainability['eco_score']:.1f}/100")
            print(f"  Emissions:   {sustainability['emissions_score']:.1f}/100")
            print(f"  Compactness: {sustainability['compactness_score']:.1f}/100")
            
            print(f"\nMetrics:")
            print(f"  Total Distance: {emissions['total_distance_km']:.2f} km")
            print(f"  Total Emissions: {emissions['total_emissions_kg']:.3f} kg CO₂")
    
    # 保存配置
    config = {
        'eco_scores': ECO_SCORES,
        'category_keywords': CATEGORY_KEYWORDS,
        'manual_corrections': MANUAL_CORRECTIONS,
        'combined_keywords': COMBINED_KEYWORDS,
    }
    
    with open(DATA_DIR / 'sustainability_config.json', 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ Config saved")
    print("\n" + "="*60)
    print("✅ Sustainability Module Complete (ULTIMATE)!")
    print("="*60)
    
    return poi_df

if __name__ == '__main__':
    main()
