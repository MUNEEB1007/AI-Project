# Converts docs/report/report.html to .docx and .pdf with Word (COM) and prints the page count.
param([string]$Name = "Goal-Aware_Imagination_Report")
$dir = Join-Path (Get-Location) "docs\report"
$html = Join-Path $dir "report.html"
$docx = Join-Path $dir "$Name.docx"
$pdf  = Join-Path $dir "$Name.pdf"
$word = New-Object -ComObject Word.Application
$word.Visible = $true
$word.DisplayAlerts = 0
try {
  Write-Output "open"; $doc = $word.Documents.Add(); $doc.Range().InsertFile($html); Write-Output "opened"
  $ps = $doc.PageSetup
  $ps.PaperSize = 7                      # A4
  $ps.TopMargin = 56.7; $ps.BottomMargin = 56.7; $ps.LeftMargin = 62; $ps.RightMargin = 62
  $sec = $doc.Sections(1)
  $f = $sec.Footers(1).Range
  $f.Text = ""
  $f.ParagraphFormat.Alignment = 1
  [void]$doc.Fields.Add($f, 33)          # page number
  $f.Font.Name = "Times New Roman"; $f.Font.Size = 9
  $doc.Fields.Update() | Out-Null
  Write-Output "saving"; $doc.SaveAs2($docx, 16)
  $doc.ExportAsFixedFormat($pdf, 17)
  $pages = $doc.ComputeStatistics(2)
  Write-Output "pages=$pages"
  $doc.Close($false)
} finally { $word.Quit() }



