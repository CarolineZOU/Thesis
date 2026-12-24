* ============================================================================
* Mass-entrepreneurship demonstration bases and firms' digital transformation
* Staggered DID on Chinese A-share listed firms, 2012-2023 (Stata)
*
* Covers the baseline regressions, event study, placebo test, winsorizing,
* sample and window changes, a concurrent-policy control, heterogeneity and
* mechanism tests reported in paper_CN.pdf. The propensity-score matching
* step is not part of this file.
*
* Data: firm-year panel built from commercial databases; not redistributed.
* Set DATA to the path of the prepared .dta before running.
* Packages: ssc install reghdfe ftools coefplot winsor2 distinct reg2docx
* ============================================================================
global DATA "innovation_panel.dta"
use "$DATA", clear

*** Standardize the outcome (z-score)
foreach var in Digital_transformationA{
    egen mean_`var' = mean(`var')
    egen sd_`var' = sd(`var')
    gen z_`var' = (`var' - mean_`var') / sd_`var'
}


*** Baseline two-way fixed-effects DID
reghdfe Digital_transformationA  DID_sc , absorb(code year) vce(r)
est store m1
reghdfe Digital_transformationA  DID_sc z_Ynvaltrd_14 z_Ynshrtrd_14 z_F040203B z_Shrhfd10 z_F050504C , absorb(code year) vce(r)
est store m2
reghdfe Digital_transformationA  DID_sc z_Ynvaltrd_14 z_Ynshrtrd_14 z_F040203B z_Shrhfd10 z_F050504C , absorb(code year Sicda) vce(r)
est store m3
reghdfe Digital_transformationA  DID_sc z_Ynvaltrd_14 z_Ynshrtrd_14 z_F040203B z_Shrhfd10 z_F050504C , absorb(code year Sicda city_reg) vce(r)
est store m4
reg2docx m1 m2 m3 m4 using huigui.docx,replace b(%9.3f) se(%9.3f) scalars(N r2 F) title(表1基准回归表格1) note(***p<0.01,**p<0.05,*p<0.10)


*** Parallel trends / event study (policy year = 2016)
gen event = year - 2016 if Treat_sc==1
tab event, gen(eventt)
forvalues i = 1/12{
    replace eventt`i' = 0 if eventt`i' == .
}
drop eventt1

// Event-study regression
reghdfe Digital_transformationA  eventt2 eventt3 eventt4 eventt5 eventt6 eventt7 eventt8 eventt9 eventt10 eventt11 eventt12 ,a(code year) vce(r)
estimates store myreg

// Mean of the pre-policy coefficients: eventt2-eventt4 are years -3 to -1
// (eventt1 = year -4 is the omitted base period; eventt5 = policy year)
forvalue i=2/4{
    gen b_`i' = _b[eventt`i']
}
gen avg_coef = (b_2+b_3+b_4)/3
su avg_coef

// Plot the dynamic coefficients
coefplot, ///
    keep(eventt*)   ///
    coeflabels(eventt2 = "-3"   			///
    eventt3 = "-2"             ///
    eventt4 = "-1"             ///
    eventt5 = "0"              ///
	eventt6 = "1"              ///
    eventt7  = "2"             ///
    eventt8  = "3"             ///
    eventt9  = "4"             ///
    eventt10 = "5"             ///
    eventt11  = "6"            ///
    eventt12  = "7")           ///
    vertical                       ///
    yline(0)                       ///
    ytitle("回归系数")               ///
    xtitle("相对双创示范基地设立年份的时间") ///
    addplot(line @b @at)                 ///
    ciopts(recast(rcap))                 ///
    scheme(s1mono)
graph export "article1_1.png", as(png) replace width(800) height(600)


*** Placebo test: 500 random assignments of treated firms and policy years
clear
use "$DATA"
// Baseline DID coefficient for reference: 0.1039
reghdfe Digital_transformationA DID_sc z_Ynvaltrd_14 z_Ynshrtrd_14 z_F040203B z_Shrhfd10 z_F050504C,a(year code) vce(r)
// Number of treated firms: 2297
bys Treat_sc: distinct code

// Policy year for each city
gen aaa=year if DID_sc==1
bys city_reg:egen action=min(aaa)
drop aaa
// Treatment-group indicator
bys code:egen treat=max(DID_sc)
replace treat=1 if action<3000

** Placebo loop
mat b = J(500,1,0)
mat se = J(500,1,0)
mat p = J(500,1,0)
forvalues i=1/500{
 use "$DATA", clear
 xtset code year
 gen aaa=1
 bys code:gen bbb=sum(aaa)
 sample 1 if bbb!=1, count by(code)
 drop if bbb==1
 sample 2297, count
 keep  year code
 rename year policy_year
 save placebo_draw, replace
 merge 1:m code using "$DATA"
 xtset code year
 gen treat_aw = (_merge == 3)
 gen period = (year >= policy_year)
 gen did = treat_aw*period
 qui reghdfe Digital_transformationA did z_Ynvaltrd_14 z_Ynshrtrd_14 z_F040203B z_Shrhfd10 z_F050504C,a(year code) vce(r)
 mat b[`i', 1] = _b[did]
 mat se[`i', 1] = _se[did]
 mat p[`i', 1] = 2 * ttail(e(df_r), abs(_b[did]/_se[did]))

}
svmat b, names(coef)
svmat se, names(se)
svmat p, names(pvalue)
drop if pvalue1==.
label var pvalue1 p值
label var coef1 估计系数
keep coef1 se1 pvalue1


twoway ///
  (kdensity coef1, yaxis(2) lcolor(gs8) lwidth(medthin)) ///
  (scatter pvalue1 coef1, yaxis(1) msymbol(oh) mcolor(maroon) msize(small)) ///
  , ///
  xlabel(-0.15(0.05)0.15, nogrid format(%4.2f) labsize(small)) ///
  ytitle("p 值", orientation(horizontal) axis(1)) ///
  ytitle("核密度", orientation(horizontal) axis(2)) ///
  ylabel(0(0.2)1, nogrid axis(1) format(%4.1f) angle(0)) ///
  ylabel(, axis(2) angle(0)) ///
  xline(0.1039, lcolor(gs10) lpattern(dash) lwidth(thin)) ///
  yline(0.1, axis(1) lcolor(gs10) lpattern(dash) lwidth(thin)) ///
  xtitle("估计系数", size(small)) ///
  legend(order(1 "估计系数核密度" 2 "p值") size(small)) ///
  plotregion(style(none)) ///
  graphregion(color(white)) ///
  scheme(s1mono) ///
  saving("安慰剂检验图.gph", replace)

* Reload the panel for the remaining robustness checks
use "$DATA", clear

*** Robustness: winsorize at 1% / 99% within firm
preserve
winsor2 Digital_transformationA z_Ynvaltrd_14 z_Ynshrtrd_14 z_F040203B z_Shrhfd10 z_F050504C, cuts(1 99) gen(*_w1) by(code)
reghdfe Digital_transformationA_w1  DID_sc z_Ynvaltrd_14_w1 z_Ynshrtrd_14_w1 z_F040203B_w1 z_Shrhfd10_w1 z_F050504C_w1, absorb(code year Sicda city_reg) vce(r)
est store m6
reg2docx m6 using suowei1.docx,replace b(%9.3f) se(%9.3f) scalars(N r2 F) title(表1缩尾表格1) note(***p<0.01,**p<0.05,*p<0.10)
restore

*** Robustness: winsorize at 5% / 95% within firm
preserve
winsor2 Digital_transformationA z_Ynvaltrd_14 z_Ynshrtrd_14 z_F040203B z_Shrhfd10 z_F050504C, cuts(5 95) gen(*_w5) by(code)
reghdfe Digital_transformationA_w5  DID_sc z_Ynvaltrd_14_w5 z_Ynshrtrd_14_w5 z_F040203B_w5 z_Shrhfd10_w5 z_F050504C_w5, absorb(code year Sicda city_reg) vce(r)
est store m7
reg2docx m7 using suowei2.docx,replace b(%9.3f) se(%9.3f) scalars(N r2 F) title(表1缩尾表格2) note(***p<0.01,**p<0.05,*p<0.10)
restore


*** Robustness: drop selected western provinces and the four municipalities
preserve
gen city_flag = 1
replace city_flag = 0 if inlist(prov_reg, "甘肃省", "青海省", "宁夏回族自治区", "新疆维吾尔自治区", "西藏自治区", "云南省", "贵州省")
replace city_flag = 0 if inlist(city_reg, "北京市", "天津市", "上海市", "重庆市")
keep if city_flag == 1
reghdfe Digital_transformationA  DID_sc z_Ynvaltrd_14 z_Ynshrtrd_14 z_F040203B z_Shrhfd10 z_F050504C , absorb(code year) vce(r)
est store m9
reg2docx m9 using tiaozheng.docx, replace b(%9.3f) se(%9.3f) scalars(N r2 F) title(表1调整地区范围表格1) note(***p<0.01,**p<0.05,*p<0.10)
restore

*** Robustness: keep 2016 onward only
preserve
gen year_2016 = 1
replace year_2016 = 0 if year < 2016
keep if year_2016 == 1
reghdfe Digital_transformationA  DID_sc z_Ynvaltrd_14 z_Ynshrtrd_14 z_F040203B z_Shrhfd10 z_F050504C , absorb(code year) vce(r)
est store m10
reg2docx m10 using tiaozheng2.docx, replace b(%9.3f) se(%9.3f) scalars(N r2 F) title(表1调整时间窗口表格2) note(***p<0.01,**p<0.05,*p<0.10)
restore


*** Robustness: control for a concurrent policy (DID_in)
reghdfe Digital_transformationA  DID_sc z_Ynvaltrd_14 z_Ynshrtrd_14 z_F040203B z_Shrhfd10 z_F050504C , absorb(code year) vce(r)
est store m1
reghdfe Digital_transformationA  DID_sc DID_in z_Ynvaltrd_14 z_Ynshrtrd_14 z_F040203B z_Shrhfd10 z_F050504C , absorb(code) vce(r)
est store m2
reg2docx m1 m2 using tongqi.docx,replace b(%9.3f) se(%9.3f) scalars(N r2 F) title(表1排除同期政策表格1) note(***p<0.01,**p<0.05,*p<0.10)

*** Heterogeneity: region (east / central / west) and factor intensity
reghdfe Digital_transformationA  DID_sc z_Ynvaltrd_14 z_Ynshrtrd_14 z_F040203B z_Shrhfd10 z_F050504C if 是否属于东部==1, absorb(code year Sicda city_reg) vce(r)
est store m1
reghdfe Digital_transformationA  DID_sc z_Ynvaltrd_14 z_Ynshrtrd_14 z_F040203B z_Shrhfd10 z_F050504C if 是否属于中部==1, absorb(code year Sicda city_reg) vce(r)
est store m2
reghdfe Digital_transformationA  DID_sc z_Ynvaltrd_14 z_Ynshrtrd_14 z_F040203B z_Shrhfd10 z_F050504C if 是否属于西部==1, absorb(code year Sicda city_reg) vce(r)
est store m3
reghdfe Digital_transformationA  DID_sc z_Ynvaltrd_14 z_Ynshrtrd_14 z_F040203B z_Shrhfd10 z_F050504C if 技术密集型==1, absorb(code year Sicda city_reg) vce(r)
est store m4
reghdfe Digital_transformationA  DID_sc z_Ynvaltrd_14 z_Ynshrtrd_14 z_F040203B z_Shrhfd10 z_F050504C if 资产密集型==1, absorb(code year Sicda city_reg) vce(r)
est store m5
reghdfe Digital_transformationA  DID_sc z_Ynvaltrd_14 z_Ynshrtrd_14 z_F040203B z_Shrhfd10 z_F050504C if 劳动密集型==1, absorb(code year Sicda city_reg) vce(r)
est store m6
reg2docx m1 m2 m3 m4 m5 m6 using yizhixing.docx,replace b(%9.3f) se(%9.3f) scalars(N r2 F) title(表1异质性检验表格1) note(***p<0.01,**p<0.05,*p<0.10)

*** Mechanisms: R&D spending, patents, city-level digital financial inclusion
reghdfe Digital_transformationA  DID_sc z_Ynvaltrd_14 z_Ynshrtrd_14 z_F040203B z_Shrhfd10 z_F050504C , absorb(code year) vce(r)
est store m1
reghdfe RDSpendSum  DID_sc z_Ynvaltrd_14 z_Ynshrtrd_14 z_F040203B z_Shrhfd10 z_F050504C , absorb(code year) vce(r)
est store m2
reghdfe Digital_transformationA RDSpendSum DID_sc z_Ynvaltrd_14 z_Ynshrtrd_14 z_F040203B z_Shrhfd10 z_F050504C , absorb(code year) vce(r)
est store m3
reghdfe Patents4  DID_sc z_Ynvaltrd_14 z_Ynshrtrd_14 z_F040203B z_Shrhfd10 z_F050504C , absorb(code year) vce(r)
est store m4
reghdfe Digital_transformationA Patents4 DID_sc z_Ynvaltrd_14 z_Ynshrtrd_14 z_F040203B z_Shrhfd10 z_F050504C , absorb(code year) vce(r)
est store m5
reghdfe index_aggregate_city  DID_sc z_Ynvaltrd_14 z_Ynshrtrd_14 z_F040203B z_Shrhfd10 z_F050504C , absorb(code year) vce(r)
est store m6
reghdfe Digital_transformationA index_aggregate_city DID_sc z_Ynvaltrd_14 z_Ynshrtrd_14 z_F040203B z_Shrhfd10 z_F050504C , absorb(code year) vce(r)
est store m7
reg2docx m1 m2 m3 m4 m5 m6 m7 using zhongjie.docx,replace b(%9.3f) se(%9.3f) scalars(N r2 F) title(表1中介表格1) note(***p<0.01,**p<0.05,*p<0.10)
