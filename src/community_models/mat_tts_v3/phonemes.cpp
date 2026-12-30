#include "engine/community_models/mat_tts_v3/phonemes.h"
#include "engine/framework/text/codepoints.h"
#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace engine::mat_tts_v3 {
namespace {
using word=std::u32string;
using view=std::u32string_view;
using sequence=std::vector<int>;
constexpr view vowels=U"аоуэиыяёюе";
constexpr view alphabet=U"пбтдкгфвсзхмнлршжцчщй";
constexpr view punctuation=U",.!?—…:";
bool has(view s,char32_t c) { return s.find(c)!=view::npos; }
bool one_of(view s,std::initializer_list<view> items) {
    return std::find(items.begin(),items.end(),s)!=items.end();
}
bool ends(view s,view suffix) {
    return s.size()>=suffix.size() && s.substr(s.size()-suffix.size())==suffix;
}
void rewrite(word & s,view from,view to) {
    size_t i=0;
    while((i=s.find(from,i))!=word::npos) {
        s.replace(i,from.size(),to);
        i+=to.size();
    }
}
void orthoepy(word & s) {
    if(one_of(s,{U"что",U"чтоб",U"чтобы",U"ничто"})) rewrite(s,U"чт",U"шт");
    if(one_of(s,{U"конечно",U"скучно",U"скучный",U"скучная",U"скучное",U"скучные",
                 U"нарочно",U"яичница",U"скворечник",U"прачечная",U"пустячный",
                 U"горчичник",U"девичник",U"подсвечник"})) rewrite(s,U"чн",U"шн");
    if(s==U"бог") s=U"бох";
    if(s.find(U"сегодн")==0) s[2]=U'в';
    if((ends(s,U"ого") || ends(s,U"его")) && !one_of(s,{U"строго",U"премного",U"убого",
       U"дорого",U"недорого",U"отлого",U"нестрого",U"лого",U"немного",U"полого",U"много"}))
        s[s.size()-2]=U'в';
    if(ends(s,U"ться")) s.replace(s.size()-4,4,U"ца");
    else if(ends(s,U"тся")) s.replace(s.size()-3,3,U"ца");
    static constexpr std::pair<view,view> clusters[]={
        {U"мягк",U"мяхк"},{U"лёгк",U"лёхк"},{U"легк",U"лехк"},{U"легч",U"лехч"},
        {U"чувств",U"чуств"},{U"лестниц",U"лесниц"},{U"стн",U"сн"},{U"здн",U"зн"},
        {U"рдц",U"рц"},{U"лнц",U"нц"},{U"вств",U"ств"},{U"ндск",U"нск"},{U"нтск",U"нск"},
        {U"сч",U"щ"},{U"зч",U"щ"},{U"жч",U"щ"},{U"сш",U"шш"},{U"зш",U"шш"},
        {U"сж",U"жж"},{U"зж",U"жж"},{U"дч",U"чч"},{U"тч",U"чч"},{U"дц",U"ц"},
        {U"тц",U"ц"},{U"дск",U"цк"},{U"тск",U"цк"},{U"дств",U"цтв"},{U"тств",U"цтв"}
    };
    for(auto pair:clusters) rewrite(s,pair.first,pair.second);
}
int vowel_id(char32_t c,int index,int stress,char32_t prev,bool weak,bool suffix) {
    bool hard=has(U"шжц",prev);
    if(index==stress) {
        if(c==U'и' && hard) return 17;
        constexpr int stressed[]={12,13,14,15,16,17,12,13,14,15};
        return stressed[vowels.find(c)];
    }
    if(has(U"ую",c)) return 20;
    if(c==U'ы') return 23;
    if(c==U'э') return 21;
    if(has(U"ие",c)) return hard?23:22;
    if(c==U'ё') return 13;
    bool post=suffix || (stress>=0 && index>stress);
    if(c==U'я' && weak) return 18;
    if(c==U'я' || (c==U'а' && has(U"чщ",prev))) return post?19:22;
    return !suffix && (index+1==stress || !prev || weak)?18:19;
}
// IDs 24..33 and 39..48 are alternating voiceless/voiced pairs.
// 54/55 encode sh/zh. The two v consonants do not trigger voicing.
int assimilate(int id,int next) {
    auto pair=[](int x) {return x>=39 && x<=48?x-39:x>=24 && x<=33?x-24:x==54 || x==55?x-54:-1;};
    int a=pair(id),b=pair(next);
    if(a<0) return id;
    if(next<0 || next==34 || next==49 || (next>=56 && next<=58) || (b>=0 && b%2==0))
        return id-a%2;
    if(b>=0 && next!=31 && next!=46) return id+1-a%2;
    return id;
}
struct token {
    sequence ids;
    bool prep=false,hard=false,punct=false;
};
token pronounce(word raw,bool suffix,bool prefix,bool final) {
    word s;
    int stress=-1,yo=-1,count=0;
    for(size_t i=0;i<raw.size();++i) {
        char32_t c=raw[i];
        if(c==U'+') {
            if(stress>=0 || i+1==raw.size() || !has(vowels,raw[i+1]))
                throw std::invalid_argument("Mat-TTS: invalid stress");
            stress=count;
        } else {
            if(c==U'ё' && yo<0) yo=count;
            if(has(vowels,c)) ++count;
            s+=c;
        }
    }
    if(stress<0) stress=yo;
    bool weak=stress<0 && !suffix && (prefix || one_of(s,{U"ль",U"в",U"при",U"про",U"ж",U"де",
        U"без",U"от",U"над",U"из",U"со",U"за",U"же",U"безо",U"б",U"пред",U"не",U"изо",U"надо",
        U"во",U"или",U"к",U"для",U"ни",U"о",U"обо",U"с",U"по",U"на",U"до",U"таки",U"подо",
        U"ко",U"и",U"ли",U"под",U"у",U"либо",U"ка",U"об",U"а",U"ото",U"бы",U"но",U"через"}));
    if(count>1 && stress<0 && !weak && !suffix)
        throw std::invalid_argument("Mat-TTS: unaccented word requires accentuation");
    token t;
    t.prep=stress<0 && one_of(s,{U"без",U"от",U"над",U"к",U"под",U"в",U"из",U"об",U"с",U"пред",U"через"});
    t.hard=t.prep || s==U"сверх";
    orthoepy(s);
    int vi=0;
    for(size_t i=0;i<s.size();++i) {
        char32_t c=s[i],prev=i?s[i-1]:0,next=s[i+1];
        if(has(vowels,c)) {
            if((has(U"еёюя",c) && (!prev || has(vowels,prev) || has(U"ьъ",prev))) ||
               (c==U'и' && prev==U'ь')) t.ids.push_back(59);
            t.ids.push_back(vowel_id(c,vi++,stress,prev,weak,suffix));
        } else if(!has(U"ьъ",c)) {
            auto k=alphabet.find(c);
            if(k==view::npos) throw std::invalid_argument("Mat-TTS: invalid letter");
            t.ids.push_back(int(k)+(k>=15?39:has(U"еёиюяь",next)?39:24));
        }
    }
    if(t.ids.empty()) throw std::invalid_argument("Mat-TTS: empty word");
    if(final && !t.prep) t.ids.back()=assimilate(t.ids.back(),-1);
    return t;
}
} // namespace
utterance phonemize_ru(std::string_view prepared) {
    auto text=engine::text::utf8_to_utf32(prepared);
    std::vector<token> tokens;
    word current;
    auto flush=[&]() {
        if(current.empty()) return;
        token combined;
        for(size_t start=0;;) {
            auto stop=current.find(U'-',start);
            word part=current.substr(start,stop-start);
            bool suffix=start && one_of(part,{U"то",U"либо",U"ка",U"таки",U"с",U"де"});
            bool prefix=!start && stop!=word::npos && one_of(part,{U"по",U"кое",U"из",U"во",U"в"});
            auto t=pronounce(part,suffix,prefix,stop==word::npos);
            combined.ids.insert(combined.ids.end(),t.ids.begin(),t.ids.end());
            combined.prep=t.prep;
            combined.hard=t.hard;
            if(stop==word::npos) break;
            start=stop+1;
        }
        tokens.push_back(std::move(combined));
        current.clear();
    };
    for(auto c:text) {
        if(c>=U'А' && c<=U'Я') c+=32;
        if(c==U'Ё') c=U'ё';
        if((c>=U'а' && c<=U'я') || has(U"ё+-",c)) current+=c;
        else if(c==0x301 && !current.empty() && has(vowels,current.back()))
            current.insert(current.end()-1,U'+');
        else {
            flush();
            if(has(punctuation,c)) tokens.push_back({{5+int(punctuation.find(c))},false,false,true});
            else if(!has(U" \r\t\n",c)) throw std::invalid_argument("Mat-TTS: normalize text first");
        }
    }
    flush();
    utterance out;
    for(size_t i=0;i<tokens.size();++i) {
        auto & t=tokens[i];
        auto & p=t.ids;
        if(i && (!t.punct || (p[0]==9 && !tokens[i-1].punct))) out.ids.push_back(4);
        if(!t.punct) {
            auto * next=i+1<tokens.size() && !tokens[i+1].punct?&tokens[i+1].ids:nullptr;
            if(t.prep) p.back()=assimilate(p.back(),next?next->front():-1);
            if(t.hard && next && (next->front()==16 || next->front()==22)) ++next->front();
            for(size_t j=p.size()-1;j>0;--j) p[j-1]=assimilate(p[j-1],p[j]);
            auto begin=out.ids.size();
            for(int id:p) {
                auto n=out.ids.size();
                if(n>=begin+2 && out.ids[n-1]==id && out.ids[n-2]==id) continue;
                out.ids.push_back(id);
            }
            out.words.push_back({begin,out.ids.size()});
        } else out.ids.push_back(p.front());
    }
    if(out.words.empty()) throw std::invalid_argument("Mat-TTS: missing words");
    return out;
}
} // namespace engine::mat_tts_v3
