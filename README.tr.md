<div align="center">

[English](README.md) · **Türkçe**

# Meshwork

**Yapay zekâ ajanının gerçekten bitirebildiği 3D modeller.**

Oyun objeleri, ürünler, odalar ve koca dünyalar. Python ile yazılır, teslim edilmeden önce denetlenir.

[![Testler](https://github.com/HakanBabus/Meshwork/actions/workflows/tests.yml/badge.svg)](https://github.com/HakanBabus/Meshwork/actions/workflows/tests.yml)
![Python 3.11 - 3.13](https://img.shields.io/badge/python-3.11–3.13-3776AB?logo=python&logoColor=white)
![MCP hazır](https://img.shields.io/badge/MCP-haz%C4%B1r-8A2BE2)
![MIT lisansı](https://img.shields.io/badge/lisans-MIT-2ea44f)

<img src="docs/assets/living_room.jpg" alt="Alacakaranlıkta oturma odası: yanan şömine, krem koltuk, desenli halı ve sıcak lambalar" width="100%"/>

[Başla](#başla) · [Nasıl çalışır](#ajanlar-erken-bırakır-meshwork-bıraktırmaz) · [Galeri](#galeri) · [Ajan becerisi](skills/meshwork/SKILL.md) · [MCP](docs/MCP_SETUP.md)

</div>

## Bu odayı tek cümle yaptı

> `skills/meshwork/SKILL.md` dosyasını oku, sonra `output/living_room` içine **sıcak, modern bir oturma odası** yap.

İstek bundan ibaretti (İngilizce yazılmıştı). Claude Sonnet 5.6 işi 12 dakikada ve üç inceleme turunda bitirdi. Mobilyayı, şömineyi ve ışığı kendi seçti; yazdığı [model.py](examples/living_room/model.py) dosyası yazdığı gibi duruyor; yalnızca sıkılaştırdığımız denetim, sepetin üstünde havada kalan üç battaniye rulosu bulunca onları 1 cm indirdik. <sub>Görsel, parke malzemesini iyileştirdikten sonra aynı dosyadan yeniden çekildi.</sub>

## Ajanlar erken bırakır, Meshwork bıraktırmaz

Bir ajandan 3D model isteyince çoğu zaman gri kutular ve neşeli bir "tamamdır" gelir. Meshwork ajanı tek bir komuttan geçirir ve iş sağlam olana kadar hayır der:

```console
$ uv run meshwork forge examples/chronograph
brief > build 4.0s > spec > MESH FAIL
  - OPEN_EDGES buckle: 6 open boundary edges in float32 precision.
NEXT: fix the geometry in model.py.
```

Her çalıştırmada kapılar sırayla denetlenir, ilk sorunda durulur ve tek bir sonraki adım yazılır.

```mermaid
flowchart LR
  A[Tanım] --> B[Kurulum] --> C[Ölçü] --> D[Geometri] --> E[İşçilik] --> F[Bakış] --> G([Teslim])
  F -- en ucuz duran parçayı düzelt --> B
```

| Kapı | Ajan şunları yapmadan geçemez |
| :-- | :-- |
| **Tanım** (`brief`) | konuyu, kaynaklarını ve gerçek ölçüsünü yazmak |
| **Kurulum** (`build`) | betiği çalışır hâle getirmek; yanlış çağrıda doğru imza gösterilir |
| **Ölçü** (`spec`) | boyutu, parçaları ve üçgen bütçesini tanıma uydurmak |
| **Geometri** (`mesh`) | açık kenar ve bozuk yüzey bırakmamak; her parçayı ve kopyayı onu taşıyan şeye gerçekten değdirmek |
| **İşçilik** (`craft`) | kenar, yuvarlaklık, ayrıntı, malzeme, doku ölçeği ve titreyen yüzeylerden 80/100 almak |
| **Bakış** (`look`) | görüntüleri inceleyip en zayıf parçayı söylemek ve değiştirmek; en az iki tur |

Sonunda `model.glb`, oyun objeleri için iki LOD, tarayıcıda açılan bir görüntüleyici ve bitmiş bir kapak görseli çıkar. Parçalar çıkışta malzemeye göre birleştirilir: aşağıdaki gramofon 130 yerine 24 çizim çağrısıyla gelir.

<table>
<tr>
<td width="50%"><img src="docs/assets/watch_before.jpg" alt="İlk tur: saatin kadranı çeliğin altında kalmış"/></td>
<td width="50%"><img src="docs/assets/watch_after.jpg" alt="Son hâl: deri kayışlı, ayrıntılı mavi kronograf"/></td>
</tr>
<tr>
<td><b>Önce.</b> Kadran kasanın içinde kaybolmuştu ama bütün sayısal denetimler geçmişti. Hatayı zorunlu inceleme yakaladı. <sub>(Hata bu görsel için yeniden oluşturuldu.)</sub></td>
<td><b>Teslim.</b> İnceleme turlarından sonra. <a href="examples/chronograph/model.py">Kaynak</a></td>
</tr>
</table>

## Başla

[uv](https://docs.astral.sh/uv/) ve ışın izlemeli görseller için OpenGL 4.3 gerekir (önizlemeye 3.3 yeter). Ekran kartı yoksa Mesa gibi yazılımsal OpenGL ile de çalışır, yalnızca daha yavaş olur.

```bash
git clone https://github.com/HakanBabus/Meshwork.git
cd Meshwork
uv sync
uv run meshwork forge output/my_model
```

Sonra ajanına şunu söyle:

> `skills/meshwork/SKILL.md` dosyasını oku, sonra `output/crate` içine **15 bin üçgenin altında, oyuna hazır bir bilim kurgu ikmal sandığı** yap.

MCP kullanıyorsan sunucuyu ekle. `forge` aracı aynı kapılardan geçirir. Ayrıntılar: [docs/MCP_SETUP.md](docs/MCP_SETUP.md).

```json
{
  "mcpServers": {
    "meshwork": {
      "command": "uv",
      "args": ["run", "--extra", "mcp", "--directory", "/path/to/Meshwork", "meshwork-mcp"]
    }
  }
}
```

## Hafif çalışır

- Temel kurulum NumPy dahil 68 MB. MCP desteği ve ağ onarımı isteğe bağlı ek paketlerdir.
- `import meshwork` yaklaşık 0,7 sn sürer. Atari kabini, betikten denetlenmiş ve dokulu GLB'ye yaklaşık 3 saniyede çıkar.
- GLB, glTF, USDZ, OBJ, STL, PLY, 3MF ve STEP dosyalarını dış kütüphane olmadan kendisi yazar.

<sub>Python 3.12 kurulu bir Windows dizüstünde ölçüldü.</sub>

## Token harcatmaz

- Beceri dosyası yaklaşık 1.700 token. API konuları yalnızca gerekince yüklenir.
- Bir forge çalıştırması en fazla dokuz satır yazar.
- Her inceleme turu tek görseldir: modelin bütünü iki açıdan, yanında her turda yeni parçalara geçen yakın çekimler.
- Görseller saklanır, değişmeyen model ikinci kez çizilmez.

## Galeri

<img src="docs/assets/gramophone.jpg" alt="Yaprak biçimli pirinç borulu, meşe kasalı ve taş plaklı antika gramofon" width="100%"/>

<a href="examples/gramophone/model.py">Gramofon</a> · 97.480 üçgen, iki LOD, 24 çizim çağrısı. Döner tabla, kol, ses kolu ve fren ayrı parçalardır; oyunda hareket ettirebilirsiniz.

<img src="docs/assets/shrine.jpg" alt="Gün batımında yüzen bir adada kırmızı torii kapısı ve kiraz ağacının altında küçük bir tapınak" width="100%"/>

<a href="examples/blossom_shrine/model.py">Kiraz çiçekli tapınak</a> · 128.424 üçgen, iki LOD

<img src="docs/assets/arcade.jpg" alt="Işıklı tabelası ve ekranında uzaylılar olan atari kabini" width="100%"/>

<a href="examples/arcade_cabinet/model.py">Atari kabini</a> · 19.272 üçgen, iki LOD

<table>
<tr>
<td width="50%"><img src="docs/assets/laptop.jpg" alt="Klavyesi ışıklı oyuncu dizüstüsü"/><br/><a href="examples/msi_thin_15.py">Oyuncu dizüstüsü</a> · 19,5 bin üçgen</td>
<td width="50%"><img src="docs/assets/racket.jpg" alt="Karbon tenis raketi"/><br/><a href="examples/tennis_racket.py">Tenis raketi</a> · örgü teller, 22,5 bin</td>
</tr>
<tr>
<td><img src="docs/assets/stadium.jpg" alt="Gece futbol stadyumu"/><br/><a href="examples/football_stadium.py">Futbol stadyumu</a> · 12.904 koltuk, 7,1 milyon</td>
<td><img src="docs/assets/alpine.jpg" alt="Ormanlı ve gözetleme kuleli Alp vadisi"/><br/><a href="examples/alpine_map.py">Alp vadisi</a> · aşınmış arazi ve 72 ağaç, 1,6 milyon</td>
</tr>
</table>

Bütün görseller doğrudan Meshwork'ün kendi ışın izleyicisinden çıktı. Blender yok, rötuş yok:

```bash
uv run meshwork photo examples/msi_thin_15.py -o laptop.png --lighting studio_dark
```

## Bir model neye benzer

```python
from meshwork import *

def build() -> Scene:
    s = Scene("lamp")
    s.add("base", cylinder(0.09, 0.02, bevel=0.004), mat_metal("brass"))
    s.add("stem", cylinder(0.008, 0.30, bevel=0.001), mat_metal("brass"))
    s.attach("stem", "bottom", "base", "top", embed=0.002)
    s.ground_all(0.0)
    return s
```

Parçalar adlandırılmış yuvalarla birleşir, ajan koordinat tahmin etmez. Altında şunlar var:

| | |
| :-- | :-- |
| **Şekiller** | pahlı katılar, süpürme, loft, torna, boole işlemleri, SDF karışımları |
| **Yumuşak eşya** | yastık, döşeme, perde, örtü |
| **Doğa** | aşınmalı ve nehirli arazi, üç mevsimlik ağaçlar, kaya, ot |
| **Malzemeler** | ahşap, parke, metal, deri, taş, dokuma kumaş ve etiketlerle çizimler için tuval |
| **Işık** | sekiz hazır ayar; sahnedeki her lamba ortamı gerçekten aydınlatır |
| **Ölçek** | on binlerce kopya için donanım örneklemesi |

## Blender vs Sculta vs Meshwork

| | Blender | [Sculta](https://github.com/wrong-nebula/sculta) | **Meshwork** |
| :-- | :-- | :-- | :-- |
| **Kimin için** | uygulamada elle çalışan sanatçılar | CAD tarzı parça yapan ajanlar | **bitmiş model ve sahne yapan ajanlar** |
| **Ajan ne yazar** | `bpy` betikleri | kendine özgü bir dil | **düz Python** |
| **Yarım işi durdurur mu** | hayır | sıkı geometri kontrolü ve lint | **altı kapı, en az iki görsel inceleme** |
| **Doku** | tam düğüm editörü, boyama, baking | renk, metallik ve pürüzlülük değerleri | **prosedürel ahşap, deri, kumaş, taş ve çizimler** |
| **Final görsel** | Cycles ve EEVEE | hızlı CPU önizlemesi | **yerleşik GPU ışın izleyici** |
| **Arazi ve ağaç** | var, elle ya da eklentiyle | ayrı bir araçta | **yerleşik** |
| **Oyun için LOD** | kendin kurarsın | kendin sadeleştirirsin | **iki tane, otomatik** |
| **Karakter ve animasyon** | ✅ bu işin en iyisi | ayrı bir araçta | ❌ |
| **CAD için STEP** | ❌ eklentisiz yok | ✅ kesin eğriler | yalnızca düz yüzeyler |
| **Kurulum** | yaklaşık 950 MB | ✅ yaklaşık 1,7 MB | 68 MB |
| **GPU'suz çalışır mı** | evet, daha yavaş | ✅ evet | evet, daha yavaş, yazılımsal OpenGL ile |
| **Lisans** | GPL | GPL-3.0 | **MIT** |

<sub>Sculta bilgileri ve Blender'ın kurulum boyutu Sculta'nın README'sinden. Üçünü birbiriyle kıyaslayan bir ölçüm yapmadık. Ayrıntılar: [Meshwork ve Sculta](docs/VS_SCULTA.md).</sub>

## Devamı

[Ajan becerisi](skills/meshwork/SKILL.md) · [MCP kurulumu](docs/MCP_SETUP.md) · [Mimari](ARCHITECTURE.md) · [MIT lisansı](LICENSE) <sub>(bu belgeler İngilizce)</sub>

Güzel bir şey mi yaptın? Forge klasörüyle birlikte bir pull request aç, galeriye ekleyelim.
