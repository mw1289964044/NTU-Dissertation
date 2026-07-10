import requests
import time
from bs4 import BeautifulSoup

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
}
DELAY = 2  # 增加延时，避免被封

def fetch_html(url):
    time.sleep(DELAY)
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        resp.raise_for_status()
        return resp.text
    except Exception as e:
        print(f"请求失败: {url}, 错误: {e}")
        return None

def parse_champions(custom_selector=None):
    """
    从英雄列表页面提取英雄名。
    custom_selector: 可选，用于定位英雄名链接的CSS选择器，例如 'table.wikitable a[href^="/leagueoflegends/"]'
    """
    url = "https://liquipedia.net/leagueoflegends/Champions"
    html = fetch_html(url)
    if not html:
        return []
    soup = BeautifulSoup(html, 'lxml')
    champions = []

    # 如果没有提供自定义选择器，使用默认策略：查找表格中的所有英雄链接
    if custom_selector:
        elements = soup.select(custom_selector)
    else:
        # 默认：查找英雄列表所在的表格，然后提取链接
        table = soup.find('table', class_='wikitable')
        if table:
            elements = table.find_all('a', href=True)
        else:
            # 如果找不到表格，尝试所有指向英雄页面的链接
            elements = soup.find_all('a', href=lambda h: h and h.startswith('/leagueoflegends/'))

    for a in elements:
        name = a.text.strip()
        href = a.get('href', '')
        # 进一步过滤：通常英雄页面链接包含英雄名，或者title属性包含"(Champion)"
        title = a.get('title', '')
        if name and '(Champion)' in title:
            if name not in champions:
                champions.append(name)
        # 如果没有title，但链接看起来像英雄页面（例如 /leagueoflegends/Aatrox），也可以接受
        elif name and href and '/leagueoflegends/' in href and not any(x in href for x in ['Team', 'Player', 'Portal']):
            # 避免把战队、选手等页面也提取进来
            if name not in champions:
                champions.append(name)

    return champions

def parse_players(custom_selector=None):
    """
    从选手门户页面提取选手ID。
    """
    url = "https://liquipedia.net/leagueoflegends/Portal:Players"
    html = fetch_html(url)
    if not html:
        return []
    soup = BeautifulSoup(html, 'lxml')
    players = []

    if custom_selector:
        elements = soup.select(custom_selector)
    else:
        # 默认：查找选手列表表格中的所有链接
        table = soup.find('table', class_='wikitable')
        if table:
            elements = table.find_all('a', href=True)
        else:
            elements = soup.find_all('a', href=lambda h: h and h.startswith('/leagueoflegends/'))

    for a in elements:
        name = a.text.strip()
        href = a.get('href', '')
        title = a.get('title', '')
        # 选手页面通常包含" (Player)"或链接包含"/Player"
        if name and ('(Player)' in title or '/Player' in href):
            if name not in players:
                players.append(name)
        # 也可以根据常见的选手ID格式（如无空格，含字母数字下划线）简单过滤
        elif name and len(name) > 1 and ' ' not in name and not any(x in href for x in ['Team', 'Champion', 'Portal']):
            # 避免误抓太多，只收录看起来像游戏ID的名字（通常不含空格，可能含数字）
            if name not in players:
                players.append(name)

    return players

def parse_teams(custom_selector=None):
    """
    从战队门户页面提取战队名。
    """
    url = "https://liquipedia.net/leagueoflegends/Portal:Teams"
    html = fetch_html(url)
    if not html:
        return []
    soup = BeautifulSoup(html, 'lxml')
    teams = []

    if custom_selector:
        elements = soup.select(custom_selector)
    else:
        table = soup.find('table', class_='wikitable')
        if table:
            elements = table.find_all('a', href=True)
        else:
            elements = soup.find_all('a', href=lambda h: h and h.startswith('/leagueoflegends/'))

    for a in elements:
        name = a.text.strip()
        href = a.get('href', '')
        title = a.get('title', '')
        # 战队页面通常包含" (Team)"或链接包含"/Team"
        if name and ('(Team)' in title or '/Team' in href):
            if name not in teams:
                teams.append(name)
        # 也可以按常见战队名格式（单词首字母大写等）简单过滤
        elif name and len(name) > 1 and ' ' in name and not any(x in href for x in ['Player', 'Champion', 'Portal']):
            if name not in teams:
                teams.append(name)

    return teams

def save_list(items, filename):
    with open(filename, 'w', encoding='utf-8') as f:
        for item in items:
            f.write(item + '\n')
    print(f"已保存 {len(items)} 项到 {filename}")

if __name__ == "__main__":
    # 示例：你可以根据实际页面结构传入自定义选择器，例如：
    # custom_champ_selector = 'table.wikitable a[href^="/leagueoflegends/"]'
    # champions = parse_champions(custom_selector=custom_champ_selector)

    print("开始爬取英雄名...")
    champions = parse_champions()
    save_list(champions, 'champions.txt')

    print("开始爬取选手ID...")
    players = parse_players()
    save_list(players, 'players.txt')

    print("开始爬取战队名...")
    teams = parse_teams()
    save_list(teams, 'teams.txt')

    print("完成！")