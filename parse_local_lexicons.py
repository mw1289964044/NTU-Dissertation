from bs4 import BeautifulSoup
import os

# 文件路径（根据实际文件名调整）
teams_file = "Portal_Teams.htm"
players_file = "lckplayers.html"

def parse_teams_from_local(html_file):
    """从本地战队HTML文件提取战队名"""
    with open(html_file, 'r', encoding='utf-8') as f:
        soup = BeautifulSoup(f, 'lxml')
    
    teams = set()
    
    # 根据您之前观察的结构：战队名可能在 <div class="template-box"> 内的 <a> 标签中
    # 也可能在表格中，我们采用多种策略提取
    
    # 策略1：查找所有 class="template-box" 的div
    for box in soup.find_all('div', class_='template-box'):
        a = box.find('a', href=True)
        if a:
            name = a.get_text(strip=True)
            if name and len(name) > 1:
                teams.add(name)
    
    # 策略2：查找所有指向战队页面的链接（链接中包含 "/Team" 或 "/team"）
    for a in soup.find_all('a', href=True):
        href = a['href']
        if '/Team' in href or '/team/' in href:
            name = a.get_text(strip=True)
            if name and len(name) > 1:
                teams.add(name)
    
    # 策略3：如果页面有表格，尝试提取表格中的战队名（常见于战队列表）
    for table in soup.find_all('table', class_='wikitable'):
        for row in table.find_all('tr'):
            cells = row.find_all('td')
            if len(cells) >= 1:
                # 第一列通常是战队名
                name = cells[0].get_text(strip=True)
                if name and name not in ['Team', '战队'] and len(name) > 1:
                    teams.add(name)
    
    return list(teams)

def parse_players_from_local(html_file):
    """从本地选手HTML文件提取选手ID（复用之前逻辑）"""
    with open(html_file, 'r', encoding='utf-8') as f:
        soup = BeautifulSoup(f, 'lxml')
    
    players = []
    
    # 找到 "China" 标题后的第一个表格
    china_header = soup.find('span', class_='mw-headline', string='Korea')  # 这里改成 "Korea" 因为之前是韩国选手表格
    if china_header:
        table = china_header.find_next('table', class_='wikitable')
    else:
        tables = soup.find_all('table', class_='wikitable')
        table = tables[0] if tables else None
    
    if not table:
        print("未找到选手表格")
        return []
    
    rows = table.find_all('tr')
    for row in rows:
        # 跳过表头
        if row.find('th') or 'ID' in row.get_text():
            continue
        cells = row.find_all('td')
        if len(cells) >= 1:
            player_id = cells[0].get_text(strip=True)
            if player_id and player_id not in players:
                players.append(player_id)
    
    return players

def save_list(items, filename):
    with open(filename, 'w', encoding='utf-8') as f:
        for item in items:
            f.write(item + '\n')
    print(f"已保存 {len(items)} 项到 {filename}")

if __name__ == "__main__":
    # 检查文件是否存在
    if not os.path.exists(teams_file):
        print(f"文件不存在: {teams_file}")
    else:
        print("正在解析战队文件...")
        teams = parse_teams_from_local(teams_file)
        save_list(teams, 'all_teams.txt')
    
    if not os.path.exists(players_file):
        print(f"文件不存在: {players_file}")
    else:
        print("正在解析选手文件...")
        players = parse_players_from_local(players_file)
        save_list(players, 'lck_players.txt')
    
    print("完成！")