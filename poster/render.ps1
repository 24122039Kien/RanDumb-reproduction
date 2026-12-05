param([string]$pptx, [string]$png, [int]$w = 2480, [int]$h = 3508)
$pp = New-Object -ComObject PowerPoint.Application
$pres = $pp.Presentations.Open($pptx, $true, $false, $false)
$pres.Slides(1).Export($png, "PNG", $w, $h)
$pres.Close()
$pp.Quit()
