export function apiErrorMessages(error){
  const payload = error?.response?.data
  if(!error?.response && error?.request){
    return [error.code === 'ECONNABORTED'
      ? 'The request timed out. Please try again.'
      : 'Could not connect to the server. Check your connection and try again.']
  }
  const messages = []
  function collect(value, label = ''){
    if(Array.isArray(value)){
      value.forEach((item)=>collect(item, label))
    }else if(value && typeof value === 'object'){
      Object.entries(value).forEach(([key, item])=>{
        const field = ['detail', 'non_field_errors', 'message', 'error'].includes(key)
          ? ''
          : key.replace(/_/g, ' ').replace(/^./, (letter)=>letter.toUpperCase())
        collect(item, [label, field].filter(Boolean).join(': '))
      })
    }else if(value !== null && value !== undefined && String(value).trim()){
      messages.push(label ? `${label}: ${value}` : String(value))
    }
  }
  if(typeof payload === 'string' && /<\s*(?:!doctype|html|body)\b/i.test(payload)){
    return ['The server could not complete this request. Please try again or contact support.']
  }
  collect(payload)
  return [...new Set(messages.length ? messages : [error?.message || 'The request failed. Please try again.'])]
}
