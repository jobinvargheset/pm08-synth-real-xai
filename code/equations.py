r"""Equations of the manuscript in LaTeX, converted once to Word maths (code/equations_omml.json).
python equations.py <folder with latex2mathml> <MML2OMML.XSL>   (both needed only when an equation changes)"""
import json, os, re, sys
Q = "\\text{\u2003}"       # em space
TEX = {
 "rules": r"\begin{array}{ll} \text{HDF:} & T_{\text{p}}-T_{\text{a}}\lt 8.6\text{ K and }n_{\text{r}}\lt 1380\text{ rpm}\\ \text{PWF:} & P=\frac{2\pi n_{\text{r}}}{60}T_{\text{q}}\lt 3500\text{ W or }P\gt 9000\text{ W}\\ \text{OSF:} & w{\cdot}T_{\text{q}}\gt L_{\text{type}}, @ L_{\text{type}}\in\{11000\text{, }12000\text{, }13000\}\text{ min Nm} \end{array}",
 "lr": r"\begin{array}{l} p(x)=\sigma(\beta_0+\beta^{\top}z),\\ \underset{\beta_0,\,\beta}{\text{min}}\text{ }\frac{1}{2}\|\beta\|^{2}-C\sum_{i=1}^{N}{c_i\left[y_i\text{ ln }p(x_i)+(1-y_i)\text{ ln}(1-p(x_i))\right]} \end{array}",
 "split": r"\Delta Q=Q(\pi)-\frac{N_{\text{L}}}{N}Q(\pi_{\text{L}})-\frac{N_{\text{R}}}{N}Q(\pi_{\text{R}}), @ Q_{\text{Gini}}(\pi)=2\pi(1-\pi)",
 "forest": r"p(x)=\frac{1}{B}\sum_{b=1}^{B}{p_b(x)}",
 "gbm": r"p(x)=\sigma(G_K(x)), @ G_k(x)=G_{k-1}(x)+\eta h_k(x), @ h_k(x)=-\frac{\sum_{i\in l(x)}{g_i}}{\sum_{i\in l(x)}{q_i}+\lambda}",
 "mlp": r"a_0=z, @ a_{\ell}=\text{max}(0\text{, }W_{\ell}a_{\ell-1}+b_{\ell}), @ p(x)=\sigma(W_{H+1}a_H+b_{H+1})",
 "tune": r"\theta^{*}=\underset{\theta\in\{\theta_1,\ldots,\theta_{15}\}}{\text{arg max}}\text{ AP}(f_{\theta}\text{, }D_{\text{val}})",
 "ap": r"\text{AP}=\sum_{k}{(R_k-R_{k-1})P_k}",
 "shap": r"\phi_j(x)=\sum_{S\subseteq\Omega\setminus\{j\}}{\frac{|S|!(M-|S|-1)!}{M!}\left[v_x(S\cup\{j\})-v_x(S)\right]}",
 "value": r"v_x(S)=\frac{1}{|U|}\sum_{u\in U}{f(x_S\text{, }u_{\Omega\setminus S})}, @ f(x)=v_x(\emptyset)+\sum_{j=1}^{M}{\phi_j(x)}",
 "imp": r"I_j=\frac{\sum_{i=1}^{n}{|\phi_j(x_i)|}}{\sum_{l=1}^{M}{\sum_{i=1}^{n}{|\phi_l(x_i)|}}}",
 "curves": r"h_k^{\text{ins}}(x)=s\left[f_{T_k}(x)-f_{\emptyset}\right], @ h_k^{\text{del}}(x)=s\left[f_{\Omega\setminus T_k}(x)-f_{\emptyset}\right]",
 "auc": r"\begin{array}{l} \text{AUC}_c(x)=\frac{1}{M}\sum_{k=1}^{M}{\frac{h_{k-1}^{c}(x)+h_k^{c}(x)}{2}}, @ c\in\{\text{ins, del}\},\\ F(x)=\text{AUC}_{\text{ins}}(x)-\text{AUC}_{\text{del}}(x) \end{array}",
 "gain": r"\Delta F(x)=F_{\text{SHAP}}(x)-\frac{1}{5}\sum_{o=1}^{5}{F_{\text{random},o}(x)}",
 "tau": r"\tau_{\text{b}}(u\text{, }v)=\frac{N_{\text{c}}-N_{\text{d}}}{\sqrt{(N_0-N_u)(N_0-N_v)}}, @ N_0=\frac{d(d-1)}{2}",
 "seed": r"S_{\text{seed}}=\frac{1}{3}\sum_{r=1}^{3}{\frac{1}{45}\sum_{1\le a\lt b\le 10}{\tau_{\text{b}}(I^{(r,a)}\text{, }I^{(r,b)})}}",
 "pool": r"\kappa_m^{\text{S}}=\frac{1}{5}\sum_{t\in\text{AI4I}}{\kappa_{m,t}}, @ \kappa_m^{\text{R}}=\frac{1}{2}\left[\kappa_{m,\text{Metro}}+\frac{1}{4}\sum_{t\in\text{Hydraulic}}{\kappa_{m,t}}\right]",
 "rule": r"\tau=\tau_{\text{b}}(\kappa^{\text{S}}\text{, }\kappa^{\text{R}}), @ \text{transfers}\Leftrightarrow q_{\alpha/2}(\tau^{(1)},\ldots,\tau^{(10000)})\gt 0, @ \alpha=\frac{0.05}{3}",
 "ref": r"\overline{\tau}_{\text{SR}}=\frac{1}{25}\sum_{s=1}^{5}{\sum_{t=1}^{5}{\tau_{\text{b}}(\kappa_{\cdot,s}\text{, }\kappa_{\cdot,t})}}, @ \overline{\tau}_{\text{RR}}=\frac{1}{4}\sum_{t\in\text{Hydraulic}}{\tau_{\text{b}}(\kappa_{\cdot,\text{Metro}}\text{, }\kappa_{\cdot,t})}",
 "regret": r"\text{Regret}_t=1-\frac{A_{m^{*},t}}{\underset{m}{\text{max}}\text{ }A_{m,t}}, @ m^{*}=\underset{m}{\text{arg min}}\text{ }\kappa_m^{\text{S}}",
 "cliff": r"\delta=\frac{1}{n_1n_2}\sum_{i=1}^{n_1}{\sum_{j=1}^{n_2}{\left[1(a_i\gt b_j)-1(a_i\lt b_j)\right]}}",
}
J = os.path.join(os.path.dirname(os.path.abspath(__file__)), "equations_omml.json")
NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"; m = lambda t: f"{{{NS}}}{t}"
def polish(r):
    """Limits above and below each sum; real bars over symbols."""
    from lxml import etree
    for n in r.iter(m("naryPr")):
        l = n.find(m("limLoc"))
        if l is not None: l.set(m("val"), "undOvr")
    for a in list(r.iter(m("acc"), m("limUpp"), m("groupChr"), m("bar"))):
        ch = [c.get(m("val")) for c in a.iter(m("chr"))] + [t.text for l in a.findall(m("lim")) for t in l.iter(m("t"))]
        if a.tag != m("bar") and any(c and c in "\u00af\u0304\u0305\u2015\u203e\u2014\u2013\u2212" for c in ch):
            b = etree.Element(m("bar")); p = etree.SubElement(b, m("barPr")); etree.SubElement(p, m("pos")).set(m("val"), "top"); b.append(a.find(m("e"))); b.tail = None; a.getparent().replace(a, b)
    return r
if __name__ == "__main__":
    sys.path.insert(0, sys.argv[1]); from latex2mathml.converter import convert; from lxml import etree
    x = etree.XSLT(etree.parse(sys.argv[2])); out = {}
    for k, t in TEX.items():
        r = polish(x(etree.fromstring(convert(t.replace(" @ ", Q)).encode())).getroot()); s = etree.tostring(r, encoding="unicode"); assert "\\" not in re.sub(r"<[^>]+>", "", s).replace("∖", ""), k; out[k] = s
    json.dump(out, open(J, "w", encoding="utf8"), ensure_ascii=False, indent=0); print(len(out), "equations; bars:", sum(s.count("<m:bar>") for s in out.values()))
